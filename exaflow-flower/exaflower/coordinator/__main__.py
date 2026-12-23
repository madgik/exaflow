import uvicorn

from exaflower.coordinator import load_config
from exaflower.coordinator.api import create_app


def main(config):
    uvicorn.run(
        create_app(config),
        host=config.server.host,
        port=config.server.port,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main(load_config())
