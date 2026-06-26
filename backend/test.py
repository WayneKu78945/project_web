from pathlib import Path

from flask import Flask, request

BASE_DIR = Path(__file__).resolve().parent.parent

app = Flask(__name__,
            static_folder = BASE_DIR / "web",
            static_url_path = "/")

@app.route('/')
def index():
    return 'Hello, World!'

@app.route('/test')
def test():
    data1 = request.args.get("data1", "test")
    data2 = request.args.get("data2", "test")
    

    return f"{data1}, {data2}"
app.run()
