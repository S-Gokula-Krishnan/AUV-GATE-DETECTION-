# Run the local gate detector

From the project directory, install the Python dependencies and start the Flask
web app:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Upload a JPG, PNG, or WebP image
and select **Run detection**. The first request loads the bundled YOLO model;
subsequent requests reuse it. Optional focal length, known gate size, and known
distance inputs enable approximate real-world measurements. The page can
download the detection measurements as JSON.

For live detection, allow browser camera access and select **Start webcam**.
The browser captures frames and sends them to the local Flask server for
inference; select **Stop webcam** to release the camera. Webcam access is
available on localhost in modern browsers.

The server binds only to `127.0.0.1` and runs without Flask debug mode. Set the
`PORT` environment variable to use a different local port.
