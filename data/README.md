# data/

Put the dataset files here. They are git-ignored, so they will not be uploaded
to GitHub:

- `Fake.csv`
- `True.csv`

Download: Kaggle -> search for "Fake and Real News Dataset"
(by Clement Bisaillon; based on the ISOT Fake News Dataset).

Then, from the project root, train the model:

    python train_compare_models.py
