import re
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "scripts" / "presentacoach"


class PresentaCoachStaticTests(unittest.TestCase):
    def test_required_assets_exist(self):
        for name in (
            "index.html",
            "styles.css",
            "app.js",
            "i18n.js",
            "config.js",
            "favicon.svg",
            "serve.py",
            "README.md",
        ):
            assert (FRONTEND / name).is_file(), name

    def test_all_languages_are_registered(self):
        i18n = (FRONTEND / "i18n.js").read_text(encoding="utf-8")
        for locale in ("zh-Hans", "zh-Hant", "en"):
            assert f'"{locale}"' in i18n

    def test_frontend_uses_team_lid_endpoint(self):
        html = (FRONTEND / "index.html").read_text(encoding="utf-8")
        config = (FRONTEND / "config.js").read_text(encoding="utf-8")
        server = (ROOT / "scripts" / "demo_server.py").read_text(encoding="utf-8")

        assert "./i18n.js" in html
        assert "/api/predict" in config
        assert "/presentacoach/" in server
        assert "PRESENTACOACH_DIR" in server

    def test_no_remote_script_or_stylesheet_dependencies(self):
        html = (FRONTEND / "index.html").read_text(encoding="utf-8")
        remote_asset = re.compile(
            r'(?:src|href)="https?://[^"]+\.(?:js|css)(?:\?[^"]*)?"',
            re.IGNORECASE,
        )
        assert remote_asset.search(html) is None

    def test_api_keys_are_not_embedded_in_frontend(self):
        frontend_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in FRONTEND.glob("*")
            if path.suffix in {".html", ".css", ".js", ".json"}
        )
        assert "sk-" not in frontend_text
        assert "api_key" not in frontend_text.lower()
