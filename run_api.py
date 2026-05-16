import argparse

import uvicorn

from config import settings


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--host", default=settings.api.host, type=str, help="host to bind the API server"
    )
    parser.add_argument(
        "--port", default=settings.api.port, type=int, help="port to bind the API server"
    )
    parser.add_argument(
        "--reload", default=settings.api.reload, action="store_true", help="enable auto-reload for development"
    )

    ARGS, unparsed = parser.parse_known_args()

    uvicorn.run(
        "app:app",
        host=ARGS.host,
        port=ARGS.port,
        reload=ARGS.reload,
    )


if __name__ == "__main__":
    main()
