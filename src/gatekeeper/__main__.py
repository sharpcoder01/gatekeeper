import os

import uvicorn

from .config import Settings


def main():
    uvicorn.run("gatekeeper.proxy:app", host="0.0.0.0", port=Settings().port, workers=1,
                forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS", ""))


if __name__ == "__main__":
    main()
