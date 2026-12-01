# Dataset source

UCI Machine Learning Repository: Student Performance (id 320)
https://archive.ics.uci.edu/dataset/320/student+performance
DOI: https://doi.org/10.24432/C5TG7T

This project uses the **mathematics** course file, `student-mat.csv`, with
395 records and 33 original columns. The target is `G3` (final grade, 0-20).
The source describes Portuguese secondary schools. Data should not be assumed
to represent students everywhere.

Run `python data/download_dataset.py` to obtain the original file. The script
attempts the UCI archive first, then a publicly mirrored copy. It validates
that the result has 395 rows and the expected 33 columns.

The file is semicolon-separated. It is not generated or modified by the project.
