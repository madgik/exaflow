## CONTROLLER service

### Build docker image

To build a new image you must be on the project root `Exaflow`, then

```
docker build -t <USERNAME>/exaflow_controller:<IMAGETAG> -f exaflow/controller/Dockerfile .
```

## Run with env file

The controller reads configuration from `EXAFLOW_CONTROLLER_CONFIG_FILE` if set;
otherwise it loads `exaflow/controller/config.toml` and interpolates values
from environment variables. If you use an env file, provide all variables
referenced in `exaflow/controller/config.toml`.

Create a file with the workers' locations, for example:

```
["172.17.0.1:5670", "172.17.0.1:5671", "172.17.0.1:5672"]
```

Create an env_file with the following variables (adjust as needed):

```
NODE_IDENTIFIER=controller
FEDERATION=dementia
LOG_LEVEL=INFO
FRAMEWORK_LOG_LEVEL=INFO
DEPLOYMENT_TYPE=LOCAL
WORKER_LANDSCAPE_AGGREGATOR_UPDATE_INTERVAL=30
WORKER_TASKS_TIMEOUT=20
GRPC_MAX_MESSAGE_MB=100
WORKERS_CONFIG_FILE=/home/user/workers_config.json
WORKERS_DNS=
WORKERS_PORT=
AGGREGATION_SERVER_ENABLED=false
AGGREGATION_SERVER_DNS=
```

Then start the container with:

```
docker run -d --name <CONTAINER_NAME> --env-file=.env_file <USERNAME>/exaflow_controller:<IMAGETAG>
```

## Flower algorithm discovery

When `FLOWER_ENABLED=true`, the controller loads specifications at startup from
the bundled `exaflow-flower/exaflower/algorithms` directory. Set
`FLOWER_ALGORITHM_FOLDERS` to replace that directory with a comma-separated
list. Relative paths start at the controller's working directory.

```bash
export FLOWER_ALGORITHM_FOLDERS="./exaflow-flower/exaflower/algorithms,./custom/flower"
```

Each directory is searched recursively. Every `*.json` file must define one
algorithm with `type` set to `flower` and no additional components. The
controller reads each resolved file once, skips disabled algorithms and rejects
missing directories, invalid specifications and duplicate names at startup.
The controller loads only JSON. Each enabled ID needs a matching installed
[Flower package](../../exaflow-flower/README.md#adding-an-algorithm).
The shared request validator applies the JSON specification before export.
The coordinator checks the installed algorithm's requirements at submission.

For local deployment, set the top-level `flower_algorithm_folders` in
`.deployment.toml` or pass `--flower-algorithm-folders` to `inv start-controller`
or `inv deploy`. The Invoke flag takes precedence over the environment variable,
which takes precedence over the deployment file. Controller settings under
`[flower]` in `.deployment.toml` apply when generating configs.
