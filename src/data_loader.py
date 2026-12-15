import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

drive = (
    "https://drive.google.com/uc?export=download&id=163PaX1iRx9__yR7wo027zO0LYYQvDhb5"
)
origin = "https://openpsychometrics.org/_rawdata/RWAS.zip"
sha = "17cd8767f247cda1b2fbe035e0b3658c07fcdfa647fd6cd3aa6cdebd7a5fb908"


def load_raw(local=None):
    errors = []
    sources = (
        [("Local", local)]
        if local
        else [("Google Drive", drive), ("OpenPsychometrics", origin)]
    )
    for source, url in sources:
        try:
            if local:
                blob = Path(local).read_bytes()
            else:
                with urlopen(url, timeout=35) as response:
                    blob = response.read()
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError("SHA-256 khác bản gốc")
            break
        except (OSError, ValueError) as err:
            errors.append(str(err))
    else:
        raise RuntimeError(errors)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        book = z.read("RWAS/codebook.txt").decode("latin1")
        raw = pd.read_csv(z.open("RWAS/data.csv"), encoding="latin1", low_memory=False)
    assert raw.shape == (9881, 90)
    return raw, book, source
