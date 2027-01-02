"""The documents of the repository: one version everywhere, and links that lead somewhere."""

import ast
import re
import runpy
from html import unescape
from pathlib import Path
from urllib.parse import unquote

import pytest
from runs import CALLS, LEGITIMATE, LOOPS

import brillq_fuse
from brillq_fuse.cli import main
from brillq_fuse.progress import confirms

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_the_version_is_the_same_everywhere():
    stated = re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M)[1]
    assert brillq_fuse.__version__ == stated
    assert f"\nversion: {stated}\n" in read("CITATION.cff")
    assert f"\n## {stated}" in read("CHANGELOG.md")


@pytest.mark.skipif(not (ROOT / ".github").is_dir(), reason="the source archive has no pictures")
@pytest.mark.parametrize("name", ["README.md", "SECURITY.md", "CONTRIBUTING.md", "CHANGELOG.md"])
def test_links_lead_somewhere(name):
    text = re.sub(r"(?ms)^```.*?^```", "", read(name))
    targets = [*re.findall(r"\]\(([^)\s]+)\)", text), *re.findall(r'(?:href|src|srcset)="([^"]+)"', text)]
    files = {unquote(target.split("#")[0]) for target in targets if not re.match(r"(https?|mailto):|#", target)}
    assert sorted(file for file in files if not (ROOT / file).exists()) == []
    headings = {re.sub(r"[^\w\- ]", "", line.lower()).replace(" ", "-") for line in re.findall(r"^#+ (.+)$", text, re.M)}
    assert {target[1:] for target in targets if target.startswith("#")} <= headings


def test_the_readme_shows_what_the_commands_print(capsys):
    examples = ROOT / "examples"
    for command, code in ((["replay", str(examples / "looping-run.jsonl"), "--max-cost", "1.5", "--prices", str(examples / "prices.json")], 1),
                          (["savings", str(examples / "reports.jsonl")], 0)):
        assert main(command) == code
        assert f"```text\n{capsys.readouterr().out}```\n" in read("README.md")


def test_the_readme_counts_the_runs_of_the_tests():
    assert f" {len(LEGITIMATE)} legitimate runs of {CALLS} calls that all pass" in read("README.md")
    assert f" and {len(LOOPS)} loops with the call at which each one stops" in read("README.md")


def test_the_readme_says_what_a_confirmation_is():
    table, others = re.search(r"(?s)#### What is a confirmation\n(.*?)\n## ", read("README.md"))[1].split("\nEverything else is an answer")
    examples = [ast.literal_eval(code) for line in table.split("\n|")[3:] for code in re.findall("`([^`]+)`", line.split(" | ")[1])]
    answers = [ast.literal_eval(code) for code in re.findall("`([^`]+)`", others.split(". ")[0])]
    assert (len(examples), len(answers)) == (10, 4) and all(map(confirms, examples)) and not any(map(confirms, answers))


@pytest.mark.skipif(not (ROOT / "validation").is_dir(), reason="the source archive has no measurement")
def test_the_measured_figures_are_shown_as_they_are():
    picture = runpy.run_path(str(ROOT / "validation" / "picture.py"))
    for theme in ("light", "dark"):
        for name, phone in (("measured", False), ("measured-phone", True)):
            assert read(f"docs/{name}-{theme}.svg") == picture["draw"](phone).svg(theme), "python validation/picture.py draws it again"
    section = unescape(re.search(r"(?s)## 📏 Measured on data made by others\n.*?(?=\n## )", read("README.md"))[0]).replace('width="100%"', "")
    assert f"{picture['VERDICT']} {picture['describe']()}" in section
    percentages = re.compile(r"\d+(?:\.\d+)?%")
    assert set(percentages.findall(section)) <= set(percentages.findall(picture["describe"]() + read("validation/README.md")))
