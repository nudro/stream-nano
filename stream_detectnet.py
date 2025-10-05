#!/usr/bin/env python3

import cv2
import sys
import argparse
from jetson_inference import detectNet
from jetson_utils import videoSource, cudaImage, cudaToNumpy
import numpy as np
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import io

class StreamingHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            
            while True:
                # Capture image using jetson_utils
                img = input.Capture()
                if img is None:
                    break
                    
                # Run detection with overlay
                detections = net.Detect(img, overlay=args.overlay)
                
                # Print detection count for debugging
                if len(detections) > 0:
                    print(f"Detected {len(detections)} objects")
                    for detection in detections:
                        print(f"  {net.GetClassDesc(detection.ClassID)}: {detection.Confidence:.2f}")
                
                # Print individual detection details like detectnet.py
                for detection in detections:
                    print(detection)
                
                # Convert CUDA image to numpy for streaming
                output_frame = cudaToNumpy(img)
                
                # Convert RGB to BGR for OpenCV
                output_frame = cv2.cvtColor(output_frame, cv2.COLOR_RGB2BGR)
                
                # Resize the frame to make it larger for streaming
                height, width = output_frame.shape[:2]
                scale_factor = 2.0  # Make it 2x larger
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                output_frame = cv2.resize(output_frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
                
                # Encode as JPEG
                _, buffer = cv2.imencode('.jpg', output_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(buffer)))
                self.wfile.write(b'\r\n')
                self.wfile.write(buffer.tobytes())
                self.wfile.write(b'\r\n')

if __name__ == '__main__':
    # Parse command line arguments like detectnet.py
    parser = argparse.ArgumentParser(description="Stream object detection over HTTP")
    parser.add_argument("--network", type=str, default="ssd-mobilenet", help="pre-trained model to load")
    parser.add_argument("--overlay", type=str, default="box,labels,conf", help="detection overlay flags")
    parser.add_argument("--threshold", type=float, default=0.5, help="minimum detection threshold")
    
    args = parser.parse_args()
    
    # Initialize camera using jetson_utils with maximum resolution
    input = videoSource("/dev/video0", argv=["--input-width=1920", "--input-height=1080"])
    
    # load the object detection model
    net = detectNet("ssd-mobilenet-v2", threshold=0.5)
    
    # Start server
    server = HTTPServer(('0.0.0.0', 8080), StreamingHandler)
    print("Streaming detectnet at http://10.163.1.173:8080/stream")
    print("Press Ctrl+C to stop")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()
