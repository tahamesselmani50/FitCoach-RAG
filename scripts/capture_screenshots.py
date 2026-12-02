import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = "Quelle est la fréquence minimale hebdomadaire de renforcement musculaire recommandée aux adultes ?"

def shot_retrieval(page, main, path):
    heading = main.get_by_role("heading", name=PAGE)
    table = main.get_by_test_id("stTable")
    expect(table.get_by_text("S5", exact=True)).to_be_visible()
    first, last = heading.bounding_box(), table.bounding_box()
    margin = 18
    left = min(first["x"], last["x"]) - margin
    right = max(first["x"] + first["width"], last["x"] + last["width"]) + margin
    top = first["y"] - margin
    bottom = last["y"] + last["height"] + margin
    page.screenshot(path=path, clip={"x": left, "y": top,
                                    "width": right - left, "height": bottom - top})

def capture(url, channel):
    folder = ROOT / "screenshots"
    folder.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=None if channel == 'chromium' else channel, args=['--disable-crash-reporter', '--disable-breakpad'])
        page = browser.new_page(viewport={"width": 1520, "height": 1400}, device_scale_factor=1.25)
        page.set_default_timeout(60_000)
        expect.set_options(timeout=60_000)
        page.goto(url)
        main = page.get_by_test_id("stMainBlockContainer")
        sidebar = page.get_by_test_id("stSidebar")
        expect(main.get_by_role("heading", name="Train smarter. Eat better. Recover stronger.")).to_be_visible()
        main.get_by_role("button", name="Vérifier la connexion Groq").click()
        expect(main.get_by_text("Connexion vérifiée et modèle actif", exact=False)).to_be_visible()
        main.get_by_role("button", name="Ouvrir l’assistant").click()
        expect(main.get_by_role("heading", name="Assistant", exact=True)).to_be_visible()
        sidebar.get_by_text("Bibliothèque scientifique", exact=True).click()
        expect(main.get_by_role("heading", name="Lire un extrait", exact=True)).to_be_visible()

        def nav(label):
            sidebar.get_by_text(label, exact=True).click()
            expect(main.get_by_role("heading", name=label, exact=True)).to_be_visible()

        def step(label, heading):
            main.get_by_text(label, exact=True).click()
            expect(main.get_by_role("heading", name=heading)).to_be_visible()

        def shot(name, whole=False):
            page.evaluate("window.scrollTo(0, 0); document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
            page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            if whole:
                page.set_viewport_size({"width": 1520, "height": 850})
                page.screenshot(path=folder / name)
                page.set_viewport_size({"width": 1520, "height": 1400})
            else:
                main.screenshot(path=folder / name)

        nav("Diagnostic RAG")
        expect(main.get_by_role("heading", name="Documents chargés")).to_be_visible()
        expect(main.get_by_text("Format", exact=True)).to_be_visible()
        expect(main.get_by_role("heading", name="Lire un extrait", exact=True)).to_be_hidden()
        shot("01_corpus.png")
        step("Prétraitement", "Extraction et nettoyage")
        shot("02_preprocessing.png")
        main.get_by_text("Chunks", exact=True).click()
        expect(main.get_by_text("Passage 1", exact=True)).to_be_visible()
        expect(main.get_by_text("Identifiant du document", exact=False)).to_have_count(2)
        shot("03_chunks.png")
        step("Indexation", "Embeddings et index FAISS")
        shot("04_indexation.png")

        nav("Assistant")
        question = page.get_by_placeholder("Votre question documentaire")
        question.fill(PAGE)
        question.press("Enter")
        expect(main.get_by_text("Sources citées", exact=True)).to_be_visible()
        expect(main.get_by_role("link", name=r"S4, p. 3", exact=True)).to_be_visible()
        shot("07_interface.png", whole=True)
        nav("Bibliothèque scientifique")
        nav("Assistant")
        expect(main.get_by_test_id("stChatMessage").get_by_text(PAGE, exact=True)).to_be_visible()
        nav("Diagnostic RAG")
        main.get_by_text("Retrieval", exact=True).click()
        main.get_by_role("textbox", name="Question analysée").fill(PAGE)
        main.get_by_role("button", name="Rechercher les passages").click()
        expect(main.get_by_role("heading", name=PAGE)).to_be_visible()
        expect(main.get_by_text("5 passages", exact=False)).to_be_visible()
        expect(main.get_by_text("Similarité", exact=True)).to_be_visible()
        expect(main.get_by_text("S5", exact=True)).to_be_visible()
        shot_retrieval(page, main, folder / "05_retrieval.png")
        main.get_by_text("Génération", exact=True).click()
        expect(main.get_by_text("Sources citées", exact=True)).to_be_visible()
        expect(main.get_by_text("Tokens", exact=False)).to_be_visible()
        shot("06_generation.png")
        nav("Évaluation")
        expect(main.get_by_text("Scénarios exécutés", exact=True)).to_be_visible()
        with page.expect_download() as event:
            main.get_by_role("button", name="Exporter les résultats CSV").click()
        assert event.value.suggested_filename == "fitcoach-evaluation.csv"
        nav("Assistant")
        main.get_by_role("button", name="Nouvelle conversation").click()
        expect(main.get_by_test_id("stChatMessage")).to_have_count(0)
        browser.close()
    print("Sept captures et vérifications navigateur terminées.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--channel", default="chrome", choices=["chrome", "msedge", "chromium"])
    args = parser.parse_args()
    capture(args.url, args.channel)
