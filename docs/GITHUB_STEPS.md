# GitHub setup in VS Code

The instructor awards 20 points for source code and 10 for real version-control history.
The project ZIP is not yet a public GitHub repository. It must be uploaded.

1. Sign in to https://github.com/new and create a **public** repository, e.g.
   `student-performance-data-science`.
2. In VS Code, open the project folder and run `git init` in the terminal.
3. After checking the files, run:

```bash
git add .
git commit -m "Add initial project code and README"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/student-performance-data-science.git
git push -u origin main
```

4. After you **actually** run the dataset download and test the Streamlit app,
   add the dataset and any changes you made. Commit those changes:

```bash
git add .
git commit -m "Verify dataset and analysis workflow"
git push
```

5. After you **actually** use the LangChain AI review and export the PDF, commit
   the new report and graphs:

```bash
git add .
git commit -m "Add reviewed AI decisions and Streamlit report"
git push
```

6. Enter the repository URL in the Streamlit sidebar and export the PDF again so
   its final link matches the real repository.

Only create these commits when the described work is true. Do not manufacture
old commit dates or invented development steps.

Note: GitHub may ask you to sign in via the browser or use a credential manager.
