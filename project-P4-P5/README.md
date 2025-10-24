# project-P4-P5

This folder contains the P4/P5 collaboration for the Faster R-CNN experiments.

Structure after reorganization:

- `src/` - source files
  - `train.py` - training script template (create and fine-tune Faster R-CNN)
  - `predict.py` - inference script template (load model and run on a single image)
  - `dataset.py` - dataset skeleton showing the expected target format
- `requirements.txt` - Python dependencies (keep updated)

Notes:
- A nested `.git` directory was present here before; if you want the top-level
  repository to manage all files, remove the nested git metadata with:

  ```cmd
  rmdir /S /Q d:\9517\ass1\project-P4-P5\.git
  ```

- If you prefer to keep this folder as a separate repository, consider using
  a git submodule instead. For the team workflow it's simpler to have a single
  repository at the top-level.

Next steps for P4/P5:
- P5: implement dataset parsing in `src/dataset.py` to return correct `boxes` and `labels`.
- P4: use `src/train.py` to wire model modifications and training loop.
- Both: ensure `requirements.txt` lists PyTorch, torchvision, OpenCV, numpy, etc.
# project-P4-P5
9517
