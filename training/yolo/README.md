# YOLOv10n training (step 4 model)

`YOLOv10_training.ipynb` is the Google Colab notebook that trained `models/best_model.pt`.
Its saved outputs are those of the run reported in the paper (Tables 2.4, 3.4, 3.5).

1. The labels are in `data/yolo_labels/` (3,595 YOLO `.txt` files, classes 0 = company, 1 = report, 2 = table;
   `classes.txt` also lists two unused names, and the notebook keeps classes 0-2 only). The page images are not
   included. Build `ALL.zip` with `ALL/images/<page>.png` and `ALL/label/<page>.txt` (same file names), put it in
   `MyDrive/Colab Notebooks/YOLOv10_Training/` and open the notebook in Colab with a GPU runtime.
2. Run the cells in order. The split is 80/10/10 with `random.seed(42)`; training uses the THU-MIG YOLOv10 fork
   (Ultralytics 8.1.34), `yolov10n.pt` as starting weights, 50 epochs, batch 16, image size 640.
3. The best weights are saved to `MyDrive/YOLOv10_Model_<timestamp>/best_model.pt`; copy that file to
   `models/best_model.pt` of the pipeline.

The pipeline itself runs the model with Ultralytics 8.4.32 (`requirements.txt`).
