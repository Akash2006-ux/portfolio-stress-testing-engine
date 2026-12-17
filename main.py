# author: Akash Balakrishnan

import os
from flask import Flask
from appRoutes import bp

app = Flask(__name__, template_folder="templates")
app.register_blueprint(bp)

if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=debug, port=port)