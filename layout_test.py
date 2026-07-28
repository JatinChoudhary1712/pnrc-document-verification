import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from paddleocr import LayoutDetection

SAMPLES = [
    "https://admission.pnrconline.in/studentdocuments/1075/49996269/Aadhar_Card202409021536291.pdf",
    "https://admission.pnrconline.in/studentdocuments/1075/49996269/12th_Marksheet202409021535461.jpg",
]

OUTPUT_DIR = Path("output/layout")


def download(url: str, dest_dir: Path) -> str:
    dest = dest_dir / Path(urlparse(url).path).name
    dest.write_bytes(requests.get(url, timeout=30).content)
    return str(dest)


def main():
    urls = sys.argv[1:] or SAMPLES
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = LayoutDetection(model_name="PP-DocLayoutV3")

    for url in urls:
        local_path = download(url, OUTPUT_DIR)
        for result in model.predict(input=local_path, batch_size=1):
            result.print()
            result.save_to_img(save_path=str(OUTPUT_DIR))
            result.save_to_json(save_path=str(OUTPUT_DIR))


if __name__ == "__main__":
    main()
