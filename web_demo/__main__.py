"""Start the local-only demo without loading production settings."""

import argparse
import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    uvicorn.run("web_demo.server:app", host="127.0.0.1", port=args.port)
