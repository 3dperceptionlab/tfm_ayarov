import json
import os
from flask import abort
from flask import Flask, render_template

app = Flask(__name__)
config = {}

@app.route('/')
def index():
    return render_template('index.html')  # index.html — это вкладочный интерфейс

@app.route('/<path:subpath>')
def serve_html(subpath):
    # Поддержка вложенных путей (graphics/approved → templates/graphics/approved.html)
    template_path = f"{subpath}.html"

    # Проверяем, есть ли файл в templates
    full_path = os.path.join(app.template_folder, template_path)
    if os.path.exists(full_path):
        return render_template(template_path, config=config)
    else:
        abort(404)

if __name__ == '__main__':
    with open('config.json', encoding='utf-8') as f:
        config = json.load(f)
    app.run(debug=True)
