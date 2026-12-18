# Zhangcun Yan (闫章存)

[个人主页](https://yanzhangcun.github.io/) 使用 Jekyll 生成。首页展示个人信息、学生获奖、软件著作权、团队成员、研究笔记、论文、个人经历与教学资源。点击笔记标题在新标签页打开全文。

## 目录说明

| 位置 | 用途 |
| --- | --- |
| `index.html` | 个人信息、研究介绍、教育和工作经历、报告、教学资源及页内目录 |
| `_config.yml` | 网站地址、邮箱、个人学术账号和构建设置 |
| `_includes/selected-publications.html` | 期刊论文和预印本 |
| `_includes/research-notes.html` | 笔记索引、主题筛选和独立阅读页链接 |
| `_posts/` | 已发布的 Markdown 笔记 |
| `_drafts/` | 未发布的草稿，常规构建时忽略 |
| `assets/images/` | 照片、研究配图和站点图标 |
| `assets/styles/homepage.css` | 主页、移动端和打印样式 |
| `assets/scripts/homepage.js` | 导航定位、语言切换、证书详情和笔记搜索 |
| `documents/` | 简历、学术报告、教学资料和分类阅读材料 |
| `redirects/`、`_layouts/` | 原有栏目的跳转文件和独立文章模板 |
| `_data/document-redirects.json` | 以前的 PDF 路径与新下载路径对照 |
| `404.html`、`feed.xml` | 失效网址处理和 RSS 订阅 |

## 更新成果与团队

编辑 `_data/achievements.json`。数组顺序决定首页展示顺序。证书原件有学生姓名、证书编号和二维码等信息，公开发布时请确认适宜公开。

- `members` 是团队成员名单。每人填写 `name` 和 `en`。
- `awards` 每项对应一条竞赛结果，日期保留到证书提供的精度。将原件放进 `documents/awards/`，在 `file` 中填文件名。多份原件用 `extra`、`label` 和 `label_en` 补充。PDF 的预览图放进 `assets/images/`，在 `preview` 中填文件名。
- `software` 每条对应一份计算机软件著作权登记证书。展示名和简介可简写。详情中的全名、著作权人、版本、日期及登记号与证书一致。原件放进 `documents/software/项目id.pdf`，预览图放进 `assets/images/项目id.webp`。
- 页面结构见 `_includes/achievements.html` 和 `_includes/team.html`。两类成果的详情都支持打开原件。
- 研究笔记的中英文标题和主题映射在 `_data/notes.json`，以文章的 `slug` 为键。没有译名时自动使用原题。阅读页使用 `_layouts/post.html` 和 `assets/styles/reader.css`，交互表格使用 `assets/scripts/reader.js`。

## 添加笔记

在 `_posts/` 下新建 `YYYY-MM-DD-topic-name.md`。文件名使用小写英文和连字符，日期与发布日一致。示例文件 `2026-12-01-traffic-trajectory-analysis.md` 的开头如下。

```yaml
---
layout: post
title: "Traffic trajectory analysis"
date: 2026-12-01
author: Zhangcun Yan
topic: "Transportation"
---
```

笔记会按日期倒序排列。筛选菜单由 `topic` 自动生成，`tags` 用于兼容旧的主题链接。已迁移笔记中的 `slug` 保留了原文章地址和书签，改标题或文件名时请保留它。新笔记不需要手写 `slug`，请使用唯一的英文短名。

## 更新资料与文件名

- 简历放在 `documents/profile/`，报告放在 `documents/talks/`，指导资料放在 `documents/teaching/`。更换简历时同步修改 `index.html` 的链接和简历年月。
- 图片、脚本、样式和 PDF 统一用小写英文与连字符命名。带日期的报告使用 `YYYY-MM-DD-event-type.pdf`。
- 笔记附件以站点根目录为起点，写成 `[资料名称](documents/teaching/car-following-models.pdf)`。RSS 会为这类链接补全网站地址。
- `assets/` 和 `documents/` 下的文件会随网站发布。仅放入确认可公开的文件。改动 PDF 路径后，请同步更新引用和 `_data/document-redirects.json`。使用旧书签的浏览器会经 `404.html` 跳转，下载工具应使用新地址。
- `redirects/` 中每个文件的 `permalink` 指定旧地址，`anchor` 指向首页的栏目。修改栏目 ID 时同步调整目录和跳转目标。

## 本地检查

安装 Jekyll 3.10 后，在仓库根目录运行 `jekyll serve`。检查首页、成果与证书原件、独立笔记页、原有书签、RSS、报告下载和移动端菜单。正式构建使用 `jekyll build`。

## 致谢

页面布局参考[文再文老师的个人主页](https://faculty.bicmr.pku.edu.cn/~wenzw/index.html)。原博客模板来自 [BY](https://github.com/qiubaiying/qiubaiying.github.io) 和 [Hux](https://github.com/Huxpro/huxpro.github.io)。感谢 Jekyll、GitHub Pages 和 Bootstrap。

代码许可见 [LICENSE](LICENSE)。
