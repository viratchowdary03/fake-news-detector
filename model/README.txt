Trained model files are created here:

    vectorizer.jb        fitted TF-IDF vectorizer
    lr_model.jb          fitted Logistic Regression (used by app.py)
    model_metrics.json   confusion matrix + model comparison (optional; powers
                         the "Model Insights" panel)

Create all three from the project root, after putting Fake.csv and True.csv
in the data/ folder (see data/README.md):

    python train_compare_models.py

Alternatively, run notebook/fake-news-detector-training.ipynb; its last cell
saves vectorizer.jb and lr_model.jb here (without model_metrics.json the app
still runs, and the Model Insights panel shows a note instead).

These files are not ignored by .gitignore, so you can commit them. Check their
size first (ls -lh model/): GitHub rejects single files over 100 MB.
