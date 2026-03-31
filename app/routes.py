from flask import Blueprint, render_template, request, current_app
import os
from .utils import predict_image

main = Blueprint('main', __name__)


@main.route('/', methods=['GET', 'POST'])
def index():
    result = None
    image_path = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            image_path = filepath

            result = predict_image(filepath)

    return render_template('index.html', result=result, image_path=image_path)