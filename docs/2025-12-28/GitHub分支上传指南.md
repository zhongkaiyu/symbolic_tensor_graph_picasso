# GitHub Branch 上传指南

## ? 快速操作步骤

### 1. 检查当前状态

```bash
cd /home/tim/home/symbolic_tensor_graph_picasso

# 查看当前分支
git branch

# 查看修改的文件
git status

# 查看远程仓库
git remote -v
```

---

### 2. 创建并切换到新分支

```bash
# 创建新分支（建议使用描述性名称）
git checkout -b decode-attention-docs

# 或者使用其他描述性名称
# git checkout -b feature/visualization-tools
# git checkout -b docs/decode-inference-guide
```

**分支命名建议**:
- `feature/` - 新功能
- `docs/` - 文档相关
- `fix/` - 修复
- `improve/` - 改进

---

### 3. 查看要提交的文件

```bash
# 查看所有修改
git status

# 查看具体改动
git diff
```

---

### 4. 添加文件到暂存区

#### 方案A: 添加所有修改（推荐）

```bash
# 添加所有修改的文件
git add .

# 或者明确添加特定目录
git add docs/
git add visualize_graph.py batch_visualize.py
git add README.md
```

#### 方案B: 选择性添加

```bash
# 只添加文档
git add docs/

# 只添加可视化工具
git add visualize_graph.py batch_visualize.py

# 添加特定文件
git add docs/2025-12-28/*.md
```

---

### 5. 提交更改

```bash
# 提交并添加说明信息
git commit -m "Add decode-stage inference documentation and visualization tools

- Add comprehensive documentation for decode-stage attention inference
- Add visualization tools (visualize_graph.py, batch_visualize.py)
- Organize documentation by date in docs/ directory
- Add CSV field reference guide
- Add GQA kernel comparison analysis
"

# 或者简短提交
git commit -m "Add decode inference docs and visualization tools"
```

**提交信息建议**:
- 第一行：简短描述（50字符以内）
- 空一行
- 详细说明（可选）

---

### 6. 推送到GitHub

#### 首次推送（创建远程分支）

```bash
# 推送到远程并设置上游分支
git push -u origin decode-attention-docs

# 或使用你的分支名
# git push -u origin <your-branch-name>
```

#### 后续推送

```bash
# 直接推送
git push
```

---

## ? 常见问题处理

### 问题1: 忘记在哪个分支

```bash
# 查看当前分支（带*号的是当前分支）
git branch

# 查看所有分支（包括远程）
git branch -a
```

### 问题2: 需要切换回main分支

```bash
# 保存当前工作
git stash

# 切换到main
git checkout main

# 恢复工作
git stash pop
```

### 问题3: 提交后发现有遗漏

```bash
# 添加遗漏的文件
git add <forgotten-file>

# 修改上一次提交
git commit --amend

# 强制推送（如果已经推送过）
git push -f origin <branch-name>
```

### 问题4: 想要重新命名分支

```bash
# 重命名当前分支
git branch -m new-branch-name

# 删除远程旧分支并推送新分支
git push origin :old-branch-name
git push -u origin new-branch-name
```

### 问题5: 合并冲突

```bash
# 更新main分支
git fetch origin
git checkout main
git pull

# 切回你的分支
git checkout <your-branch>

# 合并main的更新
git merge main

# 如果有冲突，解决后
git add .
git commit -m "Merge main branch"
git push
```

---

## ? 完整工作流示例

### 场景：上传今天创建的所有文档和工具

```bash
# 1. 进入项目目录
cd /home/tim/home/symbolic_tensor_graph_picasso

# 2. 查看当前状态
git status

# 3. 创建新分支
git checkout -b docs/decode-inference-2025-12-28

# 4. 查看要提交的内容
git status
git diff --stat

# 5. 添加所有新文件和修改
git add docs/
git add visualize_graph.py
git add batch_visualize.py
git add README.md
git add organize_docs.sh

# 6. 查看暂存的文件
git status

# 7. 提交
git commit -m "Add decode-stage inference documentation suite

Documentation added:
- Inference decode attention computation graph selection guide
- Forward attention flow diagrams
- Llama model decode modification guide
- CSV field reference guide
- Visualization quick start guide
- Computation graph visualization guide
- GQA kernel comparison analysis

Tools added:
- visualize_graph.py: Single file visualization tool
- batch_visualize.py: Batch visualization tool
- organize_docs.sh: Documentation organization script

Improvements:
- Organized all documentation by date in docs/ directory
- Updated main README with documentation index
- Added comprehensive examples and usage guides
"

# 8. 推送到GitHub
git push -u origin docs/decode-inference-2025-12-28

# 9. 查看推送结果
git log --oneline -5
```

---

## ? 推送后的操作

### 在GitHub上创建Pull Request

1. 访问GitHub仓库页面
2. 会看到 "Compare & pull request" 按钮
3. 点击后填写PR信息：
   - 标题：简短描述
   - 描述：详细说明改动内容
4. 选择要合并到的目标分支（通常是main）
5. 点击 "Create pull request"

### PR描述模板

```markdown
## ? 改动说明

本PR添加了decode-stage inference的完整文档套件和可视化工具。

## ? 主要内容

### 文档 (docs/2025-12-28/)
- Inference decode attention计算图选择详解
- Forward attention流程图
- llama_model decode修改指南
- 拼接逻辑修改对比
- CSV字段详解
- 计算图可视化指南
- GQA kernel对比分析

### 工具
- `visualize_graph.py`: 单文件可视化
- `batch_visualize.py`: 批量可视化
- 支持PDF/PNG/SVG/DOT输出格式

### 改进
- 按日期组织文档到 `docs/` 目录
- 更新README添加文档索引
- 添加完整的使用示例和测试结果

## ? 测试

- [x] 可视化工具测试通过（生成9个SVG文件）
- [x] 文档格式检查通过
- [x] 代码示例验证通过

## ? 相关Issue

Closes #xxx (如果有相关issue)
```

---

## ? 配置Git（如果是首次使用）

### 设置用户信息

```bash
# 设置用户名
git config --global user.name "Your Name"

# 设置邮箱
git config --global user.email "your.email@example.com"

# 查看配置
git config --list
```

### 设置SSH密钥（推荐）

```bash
# 生成SSH密钥
ssh-keygen -t ed25519 -C "your.email@example.com"

# 查看公钥
cat ~/.ssh/id_ed25519.pub

# 复制公钥内容，然后：
# 1. 访问 GitHub -> Settings -> SSH and GPG keys
# 2. 点击 "New SSH key"
# 3. 粘贴公钥内容
# 4. 保存

# 测试连接
ssh -T git@github.com
```

### 配置凭证缓存（HTTPS方式）

```bash
# 缓存密码（15分钟）
git config --global credential.helper cache

# 缓存密码（1小时）
git config --global credential.helper 'cache --timeout=3600'

# 永久存储（不推荐）
git config --global credential.helper store
```

---

## ? 查看提交历史

```bash
# 查看提交日志
git log

# 简洁格式
git log --oneline

# 图形化显示
git log --graph --oneline --all

# 查看某个文件的历史
git log -- docs/README.md

# 查看最近5次提交
git log -5
```

---

## ? 同步更新

### 获取远程更新

```bash
# 获取远程更新（不合并）
git fetch origin

# 拉取并合并
git pull origin main

# 变基（保持提交历史清晰）
git pull --rebase origin main
```

### 更新你的分支

```bash
# 确保在你的分支上
git checkout <your-branch>

# 合并main的最新改动
git merge origin/main

# 或使用rebase（推荐）
git rebase origin/main

# 推送更新
git push
```

---

## ?? 最佳实践

### ? 推荐做法

1. **创建描述性分支名**
   ```bash
   git checkout -b feature/decode-inference-docs
   ```

2. **写清晰的提交信息**
   ```bash
   git commit -m "Add: decode inference documentation"
   ```

3. **小步提交，频繁推送**
   ```bash
   # 完成一个功能就提交
   git add docs/new-feature.md
   git commit -m "Add new feature documentation"
   git push
   ```

4. **推送前检查**
   ```bash
   git status
   git diff
   git log --oneline -5
   ```

### ? 避免做法

1. ? 直接在main分支修改
2. ? 提交临时文件（`*.pyc`, `__pycache__/`, `.DS_Store`）
3. ? 提交敏感信息（密码、密钥）
4. ? 强制推送到共享分支（除非确定）

---

## ? .gitignore 建议

确保项目根目录有 `.gitignore` 文件：

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
.venv

# Jupyter
.ipynb_checkpoints

# IDEs
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Project specific
*.et
*.et.tmp
generated/
test_visualizations/
*.svg
*.pdf

# Logs
*.log
```

---

## ? 快速命令参考

```bash
# 完整工作流（一键复制）
git checkout -b your-branch-name
git add .
git commit -m "Your commit message"
git push -u origin your-branch-name

# 查看状态
git status
git log --oneline -5
git diff

# 撤销操作
git reset HEAD <file>          # 取消暂存
git checkout -- <file>         # 撤销修改
git reset --soft HEAD~1        # 撤销最后一次提交

# 清理
git clean -fd                  # 删除未跟踪文件
git stash                      # 暂存当前修改
git stash pop                  # 恢复暂存的修改
```

---

## ? 提示

1. **推送前确认**: 使用 `git status` 和 `git diff` 检查要提交的内容
2. **分支管理**: 为每个功能创建独立分支
3. **频繁提交**: 小改动多次提交，便于回滚
4. **写好注释**: 清晰的提交信息帮助团队理解改动
5. **保持同步**: 定期从main分支拉取更新

---

**最后更新**: 2025-12-28

