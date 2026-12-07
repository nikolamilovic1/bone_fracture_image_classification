# Demo

A Gradio app: upload an X-ray to get the fracture probability and a Grad-CAM heatmap of the regions behind the prediction.

```bash
python demo/app.py                                     # best checkpoint in checkpoints/
python demo/app.py --checkpoint path/to/model.ckpt
python demo/app.py --port 8080 --share                 # public Gradio link
```

The app needs a trained checkpoint. It uses `--checkpoint` if given, then the best file in `checkpoints/` and its sub-folders, then the best finished run in the W&B project (when `WANDB_API_KEY` is set). In `checkpoints/`, scores per X-ray rank above older scores per image, and a tie goes to the smaller model. The model architecture and input size are read from the checkpoint. For checkpoints saved before the config was stored, pass the model name, e.g. `--model resnet50`.

If the dataset is in `data/`, a few test images appear as clickable examples. Each comes from a different X-ray of the group-aware test split, which the model never saw.

With Docker: `make demo` (or `make demo PORT=8080`).

Research demo only. Not a medical device and not for clinical use.
