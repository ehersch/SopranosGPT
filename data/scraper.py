import time
import requests
from bs4 import BeautifulSoup
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs
from tqdm import tqdm

BASE_URL = "https://www.springfieldspringfield.co.uk"

INDEX_URL = f"{BASE_URL}/episode_scripts.php?tv-show=the-sopranos"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({"User-Agent": "SopranosGPT-Educational-Research/1.0"})


def get_soup(url):
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def get_episode_links():
    soup = get_soup(INDEX_URL)
    episodes = {}

    for link in soup.select("a[href]"):
        url = urljoin(BASE_URL, link["href"])
        parsed = urlparse(url)
        params = parse_qs(parsed.query)

        if not parsed.path.endswith("view_episode_scripts.php"):
            continue

        if params.get("tv-show") != ["the-sopranos"]:
            continue

        episode_id = params.get("episode", [None])[0]

        if episode_id:
            episodes[episode_id] = url

    return dict(sorted(episodes.items()))


def scrape_episode(url):
    soup = get_soup(url)
    container = soup.select_one(".scrolling-script-container")

    if container is None:
        raise ValueError(f"Transcript not found: {url}")

    for tag in container.select("script, style"):
        tag.decompose()

    text = container.get_text(separator="\n", strip=True)

    # Remove empty lines and normalize whitespace
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]

    return "\n".join(lines)


def main():
    episodes = get_episode_links()
    print(f"Found {len(episodes)} episodes")

    for episode_id, url in tqdm(episodes.items()):
        output_path = OUTPUT_DIR / f"{episode_id}.txt"

        # Skip previously downloaded episodes
        if output_path.exists():
            continue

        try:
            text = scrape_episode(url)
            output_path.write_text(text, encoding="utf-8")

        except requests.HTTPError as e:
            tqdm.write(f"HTTP error for {episode_id}: {e}")
            if e.response.status_code in (403, 429):
                break

        except Exception as e:
            tqdm.write(f"Error scraping {episode_id}: {e}")

        time.sleep(2)

    # Combine episodes into a single corpus
    files = sorted(OUTPUT_DIR.glob("*.txt"))

    corpus = "\n\n<|endoftext|>\n\n".join(
        file.read_text(encoding="utf-8") for file in files
    )

    Path("data/corpus.txt").write_text(corpus, encoding="utf-8")

    print(f"\nEpisodes saved: {len(files)}")
    print(f"Total characters: {len(corpus):,}")
    print(f"Total words: {len(corpus.split()):,}")
    print(f"Corpus size: {len(corpus.encode('utf-8')) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
