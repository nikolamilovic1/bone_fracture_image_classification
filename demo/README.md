# Demo Application

## Gradio Web Interface

This demo provides a web interface for bone fracture detection using the trained model.

### Usage

```bash
# Run with untrained model (for testing)
python demo/app.py

# Run with trained model checkpoint
python demo/app.py --checkpoint outputs/path/to/your/model.ckpt

# Run on different port
python demo/app.py --port 8080

# Create public URL (for sharing)
python demo/app.py --share
```

### Docker Usage

```bash
# Build and run demo
make demo

# Run on custom port
make demo PORT=8080
```

### Features

- 🖼️ Drag & drop X-ray image upload
- 🤖 Real-time fracture detection
- 📊 Confidence scoring
- 💡 Example images (if available)
- ⚠️ Medical disclaimer

### Adding Example Images

To add example X-ray images:

1. Create `demo/examples/` directory
2. Add X-ray images (jpg, png, jpeg formats)
3. Restart the demo

### Model Loading

- Without checkpoint: Uses untrained ResNet50 (for demo purposes)
- With checkpoint: Loads your trained model for real predictions

⚠️ **Medical Disclaimer**: This tool is for educational purposes only.