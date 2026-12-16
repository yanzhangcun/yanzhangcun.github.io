---
layout: post
slug: "good_tools-turtor"
title: "Git, Colab and model interpretation with SHAP"
topic: "Data & tools"
date: 2023-12-18
author: Zhangcun Yan
tags:
    - technology notebook
---

#### Saving changes with Git

In a repository that already has a remote and an upstream branch, review the changes before committing.

```shell
git status
git diff
git add <file>
git diff --staged
git commit -m "Describe the change"
git push
```

If a push returns [HTTP 403](https://stackoverflow.com/questions/7438313/pushing-to-git-returning-error-code-403-fatal-http-request-failed), check the remote with `git remote -v` and confirm that your account has write access. If you use SSH, the remote URL takes the form `git@github.com:OWNER/REPOSITORY.git`.

#### Working with files in Google Colab

Mount Google Drive, open a project directory and create a folder for the results.

```python
from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/project")
(project / "results").mkdir(parents=True, exist_ok=True)
```

Use `%cd` to change directories and `!ls` to inspect their contents.

#### PDF tools

* [Compress a PDF](https://smallpdf.com/compress-pdf)

#### Interpreting models with SHAP
1. [Using SHAP](https://blog.csdn.net/sinat_26917383/article/details/115400327)
2. [Visualizing SHAP values](https://blog.51cto.com/u_13544/8766623)
3. [机器学习模型可解释性进行到底 —— SHAP值理论（一）](https://blog.csdn.net/sinat_26917383/article/details/115400327?spm=1001.2014.3001.5501)
