import ast
import re
import sys
from pathlib import Path


def bump_version(ver: str) -> str:
    """将版本号最后一位数字 +1（支持 3 级或 4 级，如 7.9.4 -> 7.9.4.1 -> 7.9.4.2）"""
    parts = ver.strip().split(".")
    if not parts:
        return ver
    if len(parts) == 3:
        parts.append("1")
    elif parts[-1].isdigit():
        parts[-1] = str(int(parts[-1]) + 1)
    else:
        parts.append("1")
    return ".".join(parts)


def auto_bump_all_versions() -> None:
    """自动递增 main.py 与 templates/index.html 中的版本号及缓存号"""
    main_path = Path("main.py")
    html_path = Path("templates/index.html")

    if not main_path.exists():
        return

    main_text = main_path.read_text(encoding="utf-8")
    m = re.search(r'^APP_VERSION\s*=\s*"([^"]+)"', main_text, flags=re.MULTILINE)
    if not m:
        print("⚠️ 未在 main.py 中找到 APP_VERSION，跳过自动递增")
        return

    old_ver = m.group(1)
    new_ver = bump_version(old_ver)
    new_cache = "v" + new_ver.replace(".", "")

    # 1. 更新 main.py
    main_text = re.sub(
        r'^(APP_VERSION\s*=\s*")[^"]+(")',
        rf'\g<1>{new_ver}\g<2>',
        main_text,
        count=1,
        flags=re.MULTILINE,
    )
    main_text = re.sub(
        r'^(CACHE_VER\s*=\s*")[^"]+(")',
        rf'\g<1>{new_cache}\g<2>',
        main_text,
        count=1,
        flags=re.MULTILINE,
    )
    main_path.write_text(main_text, encoding="utf-8")

    # 2. 同步更新 templates/index.html（标题、右上角/左上角小标、CSS/JS 缓存参数）
    if html_path.exists():
        html_text = html_path.read_text(encoding="utf-8")
        html_text = re.sub(
            r'(<title>A股研判终端\s*v)[^<\s]+(</title>)',
            rf'\g<1>{new_ver}\g<2>',
            html_text,
        )
        html_text = re.sub(
            r'(A股研判终端\s*<small[^>]*>v)[^<]+(</small>)',
            rf'\g<1>{new_ver}\g<2>',
            html_text,
        )
        html_text = re.sub(
            r'(/static/(?:style\.css|app\.js)\?v=)[^"\']+',
            rf'\g<1>{new_ver}',
            html_text,
        )
        html_path.write_text(html_text, encoding="utf-8")

    print(f"🚀 版本号已自动递增: v{old_ver} -> v{new_ver} (CACHE_VER={new_cache})")


def main() -> None:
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

    if any_changed:
        # 只要有任意代码改动成功，自动同步递增前后端版本号与缓存号
        auto_bump_all_versions()
        # 替换完成后自动清空 patch.txt，方便下次直接粘贴
        patch_file.write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
