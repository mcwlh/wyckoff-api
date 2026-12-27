import ast
import sys
from pathlib import Path

patch_file = Path("patch.txt")
if not patch_file.exists():
    sys.exit(0)

patch_text = patch_file.read_text(encoding="utf-8").strip()
if not patch_text:
    sys.exit(0)

blocks = patch_text.split("<<<FILE:")
any_changed = False

for block in blocks[1:]:
    header, rest = block.split(">>>", 1)
    filepath = Path(header.strip())
    if not filepath.exists():
        print(f"❌ 找不到文件: {filepath}")
        sys.exit(1)

    content = filepath.read_text(encoding="utf-8")
    chunks = rest.split("<<<<<<< SEARCH")
    changed = 0

    for chunk in chunks[1:]:
        search_part, replace_part = chunk.split("=======", 1)
        replace_part = replace_part.split(">>>>>>> REPLACE", 1)[0]
        search_str = search_part.strip("\r\n")
        replace_str = replace_part.strip("\r\n")

        if search_str not in content:
            print(f"❌ [{filepath}] 未找到匹配片段:\n{search_str[:120]}")
            sys.exit(1)

        content = content.replace(search_str, replace_str, 1)
        changed += 1

    if changed > 0:
        if filepath.suffix == ".py":
            try:
                ast.parse(content)
            except SyntaxError as e:
                print(f"❌ [{filepath}] 语法错误，已中止提交: {e}")
                sys.exit(1)

        filepath.write_text(content, encoding="utf-8")
        print(f"✅ [{filepath}] 成功替换 {changed} 处")
        any_changed = True

# 替换完成后自动清空 patch.txt，方便下次直接粘贴
if any_changed:
    patch_file.write_text("", encoding="utf-8")
