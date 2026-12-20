"""Build an offline, searchable source browser from the checked-in Python files."""

import ast
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "docs/source_guide.html"


def sources():
    """Yield relative paths in reading order, starting with the public policy and its data types."""
    paths = sorted(
        path
        for directory in ("mini_pi", "src", "tests")
        for path in (ROOT / directory).rglob("*.py")
    )
    paths.extend(sorted(ROOT.glob("*.py")))
    first = ["mini_pi/mini_pi_policy.py", "mini_pi/tensor_contracts.py", "mini_pi/neural_route.py"]
    yield from first
    yield from (
        path.relative_to(ROOT).as_posix()
        for path in paths
        if path.relative_to(ROOT).as_posix() not in first
    )


def render_file(relative):
    """Escape source as text and link every documented class and function to its line number."""
    path = ROOT / relative
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    # Preserve the original course_chain anchor used by the older state-feedback demonstration.
    anchor = relative[:-3].replace("/", "-") if path.stem == "__init__" else path.stem
    title = escape(" ".join((ast.get_docstring(tree) or "").split()))
    nodes = sorted(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
        ),
        key=lambda n: n.lineno,
    )
    links = "".join(f'<a href="#{anchor}-L{n.lineno}">{escape(n.name)}</a>' for n in nodes)
    lines = "".join(
        f'<span id="{anchor}-L{i}">{escape(line)} </span>'
        for i, line in enumerate(source.splitlines(), 1)
    )
    return f"""<details id="{anchor}"><summary><b>{relative}</b><small>{title}</small></summary>
    <div class="symbols"><a href="../{relative}">Open file</a>{links}</div><pre>{lines}</pre></details>"""


def main():
    """Generate a portable source guide with no network requests or third-party dependencies."""
    entries = [render_file(relative) for relative in sources()]
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Mini_PI | Source guide</title>
    <style>
    body{font:16px/1.55 system-ui;margin:0;background:#f3f6f7;color:#163141}
    main{max-width:1100px;margin:auto;padding:32px 20px}a{color:#006655}
    h1{font-size:32px;margin-bottom:4px}input{font:inherit;padding:10px 15px;border:1px solid #83a6ae;border-radius:6px;width:100%;box-sizing:border-box}
    nav{position:sticky;top:0;padding:12px 0;background:#f3f6f7;z-index:1}
    details{background:white;padding:13px 18px;border:1px solid #d6e1e3;margin:8px 0;border-radius:7px;scroll-margin-top:85px}
    summary{cursor:pointer;overflow-wrap:anywhere}small{display:block;color:#436371;margin-left:20px}
    .symbols{display:flex;gap:6px 14px;flex-wrap:wrap;margin:12px 0;font-size:14px}
    pre{counter-reset:line;overflow:auto;font:14px/1.65 ui-monospace,monospace;background:#f6f9fa;padding:8px}
    pre span{display:block;min-width:max-content;scroll-margin-top:90px}
    pre span:before{counter-increment:line;content:counter(line);display:inline-block;text-align:right;color:#557179;width:3.2em;margin-right:18px;user-select:none}
    pre span:target{background:#ffe8b6}</style>
    <main><a href="../README.md">README</a> · <a href="variables.md">Tensor guide</a> · <a href="../dataflow_inspector.html">Experiment results</a>
    <h1>Mini_PI source guide</h1><p>Start with the policy, then inspect the input tensors or the route sampler. Select a symbol to jump to its implementation.</p>
    <nav><input type="search" placeholder="Find a file, symbol or variable" aria-label="Search source"><output></output></nav>"""
    page += "".join(entries)
    page += """</main><script>
    const input = document.querySelector("input");
    const files = [...document.querySelectorAll("details")];
    // Filter by the full source text without sending any part of the query over the network.
    function filterSource() {
      const words = input.value.toLowerCase().trim().split(/\\s+/);
      for (const file of files) {
        const content = file.textContent.toLowerCase();
        file.hidden = !words.every(word => content.includes(word));
      }
      document.querySelector("output").value = files.filter(file => !file.hidden).length + " / " + files.length + " files";
    }
    // Expand a folded source section before jumping to the requested line.
    function revealTarget() {
      const line = document.getElementById(location.hash.slice(1));
      if (!line) return;
      const file = line.closest("details");
      if (file.hidden) { input.value = ""; filterSource(); }
      file.open = true;
      line.scrollIntoView();
    }
    input.addEventListener("input",filterSource);
    window.addEventListener("hashchange",revealTarget);
    filterSource();
    revealTarget();
    </script></html>"""
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
