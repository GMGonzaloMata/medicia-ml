"""SageMaker-compatible HTTP boundary. Payloads are never logged."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from inference import InputError, Model

MAX_BODY = 2 * 1024 * 1024

class Server(HTTPServer):
    def handle_error(self, request, client_address):
        pass

def handler(model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def respond(self,status,content):
            payload=json.dumps(content,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def do_GET(self):
            if self.path=='/ping': self.respond(200,{'status':'ready'})
            else: self.respond(404,{'error':'not_found'})
        def do_POST(self):
            self.connection.settimeout(10)
            if self.path=='/ping':
                self.respond(200,{'status':'ready'})
                return
            if self.path!='/invocations':
                self.respond(404,{'error':'not_found'})
                return
            if self.headers.get('Content-Type','').split(';',1)[0].strip().lower()!='application/json':
                self.respond(415,{'error':'json_required'})
                return
            try:
                length=int(self.headers.get('Content-Length',''))
            except ValueError:
                self.respond(411,{'error':'length_required'})
                return
            if not 0<length<=MAX_BODY:
                self.respond(413,{'error':'invalid_body_size'})
                return
            try:
                raw=self.rfile.read(length)
                if len(raw)!=length: raise ValueError()
                request=json.loads(raw)
            except (ValueError,RecursionError,TimeoutError):
                self.respond(400,{'status':'unscored','reason':'invalid_json'})
                return
            try:
                score=model.score(request)
            except InputError as exc:
                self.respond(422,{'status':'unscored','reason':str(exc)})
                return
            except Exception:
                self.respond(500,{'status':'error','reason':'inference_failed'})
                return
            self.respond(200,{'status':'scored','model':'hvi-combined',
                              'target':'lvwt_gte_13_flag','score':score,'research_only':True})
    return Handler

if __name__=='__main__':
    if sys.argv[1:] not in ([],['serve']): raise SystemExit('Expected serve.')
    model=Model(os.environ.get('MODEL_DIR','/opt/ml/model'))
    Server(('0.0.0.0',8080),handler(model)).serve_forever()
