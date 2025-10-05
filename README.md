# NVIDIA Jetson Nano Remote Detection Streaming

This project demonstrates how to run object detection on a Jetson Nano and view the results remotely from a local Linux machine via SSH.

![Architecture Diagram](diagram.png)

## Goal

SSH into your Jetson Nano from a local Linux machine and stream object detection results over HTTP to view in a web browser.

## SSH Setup

### 1. Find Jetson Nano IP Address
On the Jetson Nano:
```bash
hostname -I
# or
ip addr show
```

### 2. Enable SSH on Jetson Nano
On the Jetson Nano:
```bash
sudo systemctl enable ssh
sudo systemctl start ssh
sudo systemctl status ssh
```

### 3. Configure SSH Server for X11 (Optional)
On the Jetson Nano:
```bash
sudo nano /etc/ssh/sshd_config
```
Uncomment or add:
```
X11Forwarding yes
X11DisplayOffset 10
X11UseLocalhost no
```
Restart SSH:
```bash
sudo systemctl restart ssh
```

### 4. Configure SSH Client on Local Machine
On your local Linux machine:
```bash
sudo nano /etc/ssh/ssh_config
```
Add or uncomment:
```
ForwardX11 yes
ForwardX11Trusted yes
```

Install X11 utilities:
```bash
sudo apt update
sudo apt install xauth x11-apps
```

### 5. Test SSH Connection
On your local machine:
```bash
ssh -X -v ordun@<nano_ip_address>
```

Replace `ordun` with your actual username on the Nano.

### 6. Verify X11 Forwarding (Optional)
In the SSH session on the Nano:
```bash
echo $DISPLAY
# Should show: localhost:10.0
xeyes  # Test X11 app
```

## Methods Tested

### 1. X11 Forwarding
**Setup:**
```bash
# SSH with X11 forwarding
ssh -X ordun@<nano_ip>

# In SSH session, run detectnet
cd jetson-inference/build/aarch64/bin
./detectnet.py /dev/video0 --model=dashcamnet
```

**Result:** Failed due to CUDA/OpenGL interop issues over X11. The Nano's GPU couldn't create OpenGL contexts on the local machine. **This method will not work with GPU-accelerated applications.**

### 2. VNC
**Setup:**
```bash
# On Jetson Nano
sudo apt install x11vnc
x11vnc -display :0 -shared -forever -rfbport 5900

# On local machine
sudo apt install tigervnc-viewer
vncviewer <nano_ip>:5900

# In VNC session, run detectnet
cd jetson-inference/build/aarch64/bin
./detectnet.py /dev/video0 --model=dashcamnet
```

**Result:** Worked but had significant lag with real-time video and GPU workloads. **Use only if HTTP streaming is not available.**

### 3. HTTP Streaming (Recommended Solution)
**Setup:**
```bash
# SSH to Jetson Nano
ssh ordun@<nano_ip>

# Copy and run streaming script
python3 stream_detectnet.py

# On local machine
# Open browser: http://<nano_ip>:8080/stream
```

**Result:** Best performance with low latency and no OpenGL context issues. **This is the recommended method.**

## Final Implementation

The `stream_detectnet.py` script:
- Uses `jetson_utils` for camera capture
- Runs `ssd-mobilenet-v2` detection with 80+ classes
- Streams annotated frames as MJPEG over HTTP
- Resizes output to 2x for better visibility
- Works in any web browser

## Key Learnings

1. **X11 Forwarding:** Fails with GPU-accelerated OpenGL applications due to CUDA/OpenGL interop issues
2. **VNC:** Works but introduces significant latency for real-time video and GPU workloads
3. **HTTP Streaming:** Optimal for remote viewing with minimal overhead and no OpenGL context issues

## Do You Need X11/VNC for HTTP Streaming?

**No.** HTTP streaming works independently and does not require X11 or VNC setup. The streaming script runs entirely through SSH and serves video over HTTP. X11 and VNC are alternative methods that were tested but are not needed for the final solution.

## Usage

```bash
# Copy script to Nano
scp stream_detectnet.py ordun@<nano_ip>:~/

# Run on Nano
ssh ordun@<nano_ip>
python3 stream_detectnet.py

# View stream
# Open http://<nano_ip>:8080/stream in browser
```

## Requirements

- Jetson Nano with jetson-inference installed
- Camera connected to `/dev/video0`
- Network connectivity between Nano and local machine

## Building jetson-inference from Source

To build jetson-inference from source on your Jetson Nano, follow the official build instructions:

**Build Guide:** [https://github.com/dusty-nv/jetson-inference/blob/master/docs/building-repo-2.md](https://github.com/dusty-nv/jetson-inference/blob/master/docs/building-repo-2.md)

This guide covers:
- Prerequisites and dependencies
- Building the repository
- Installing Python bindings
- Setting up models and networks
