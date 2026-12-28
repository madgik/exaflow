# Codebase Map & Module Ownership

- **Scope:** Directory and module lookup map with key symbols and focused test
  files.

## Top-Level Layout

| Path | Role | Key Files |
| --- | --- | --- |
| `exaflow/` | Core Python package (controller, worker, agg server, algorithms, protos) | `exaflow/__init__.py` |
| `exadata-validator/` | Separate `uv` CLI package for offline DuckDB data-model validation | `validator/commands.py`, `AGENTS.md` |
| `kubernetes/` | Helm v2 chart (`exaflow`), values, templates, cluster docs | `Chart.yaml`, `values.yaml`, `AGENTS.md` |
| `tests/` | Standalone, algorithm-validation, prod-env suites, fixtures, test data, generators | `tests/README.md`, `worker_data_paths_builder.py` |
| `.agents/skills/` | Algorithm scaffold/validate skills & shared layout resolver | `algorithm_layout.py`, `integrate_new_algorithm.py`, `validate_algorithms.py` |
| `.github/workflows/` | 11 CI/CD workflows + `docker-bake.hcl` | `lint.yml`, `standalone_tests.yml`, `prod_env_tests.yml` |
| `documentation/` | Human API/algorithm/setup docs + LLM wiki (`documentation/context/`) | `api-specification.md`, `rabbitmq-analysis.md` |
| Root tooling | Local dev lifecycle, CLI request runner, audit log parser, dep lockfile | `tasks.py`, `.deployment.sample.toml`, `run_analysis`, `federation_info.py`, `pyproject.toml` |

## Shared Core (`exaflow/`)

| File | Key Symbols | Focused Tests |
| --- | --- | --- |
| `exaflow/__init__.py` | `EXAREME3_ALGORITHM_FOLDERS`, `exareme3_algorithm_classes`, `exareme3_preprocessing_step_classes`, `DType`, `AttrDict` | `test_algorithm_discovery_location.py`, `test_import_algorithm_modules_idempotent.py` |
| `exaflow/datatypes.py` | `StatType`, `CATEGORICAL_STAT_TYPES`, `NUMERICAL_STAT_TYPES`, `DType`, `is_integer_code`, `validate_enumeration_codes` | `test_duck_db_csv_loader_types.py`, `controller/services/test_cde_level_order.py` |
| `exaflow/column_names.py` | `SUBJECT_ID_COL`, `VISIT_ID_COL`, `DATASET_COL` | — |
| `exaflow/data_filters.py` | `validate_filter`, `build_filter_clause`, `FilterError` | `test_udf_db_filters.py` |
| `exaflow/worker_communication.py` | `BadUserInput`, `InsufficientDataError`, `AnalysisExecutionError`, `DataModelUnavailable`, `DatasetUnavailable`, `WorkerInfo`, `DatasetInfo`, `CommonDataElement`, `CommonDataElements`, `RunUdfSystemArgs`, `TabularDataResult` | `controller/services/test_cde_level_order.py`, `controller/test_worker_rpc_errors.py` |
| `exaflow/grpc_options.py` | `DEFAULT_GRPC_MAX_MESSAGE_MB = 100`, `grpc_max_message_mb`, `grpc_message_options` | `test_worker_grpc_message_size.py` |
| `exaflow/logging_utils.py` | `safe_log_value`, `request_logger` | `test_request_logging.py` |
| `exaflow/utils.py` | `sign_output`, `verify_output_signature`, `AttrDict`, `Singleton` | `exareme3/cluster/` |
| `exaflow/udf_result_serialization.py` | `UDF_RESULT_FORMAT_JSON_BYTES_V1`, `encode_udf_result`, `decode_udf_result` | `test_worker_run_udf_response.py` |
| `exaflow/aggregation_types.py`, `aggregation_serialization.py` | `AggregationType`, `ndarray_to_bytes`, `bytes_to_ndarray`, `values_to_bytes`, `bytes_to_values` | `aggregation_server/` |

## Controller (`exaflow/controller/`)

| Path | Responsibility & Key Symbols | Focused Tests (`tests/standalone_tests/...`) |
| --- | --- | --- |
| `__init__.py`, `config.toml`, `Dockerfile` | Config load (`EXAFLOW_CONTROLLER_CONFIG_FILE`) & startup normalizers (`output_signing_key`, log levels, gRPC size) | `controller/test_controller_probes.py` |
| `http/` | FastAPI app (`app.py`), 13 routes (`endpoints.py`), `16 MiB` limit (`request_body_limit.py`), plain-text `ERROR_RESPONSES` (`error_handlers.py`), `server_config.py` | `controller/test_controller_probes.py`, `controller/services/test_analysis_service.py` |
| `services/api/` | `AnalysisRequestDTO`, `RequestID` regex, `validate_analysis_request` (`PreparedAnalysis`), spec DTOs, `MAX_REQUEST_BODY_BYTES` | `controller/services/api/test_validate_algorithm_request.py`, `test_preprocessing_output_specifications.py` |
| `services/{analysis_service,analysis_execution,controller_shutdown}.py` | Shared HTTP/AMQP `run_analysis`, `analysis_slot`, `run_blocking` shield, in-flight RPC cancel & shutdown constants | `controller/services/test_analysis_service.py`, `controller/services/test_shutdown_budget.py`, `test_kill_controller.py` |
| `services/{specifications,algorithm_execution_strategy_factory,strategy_interface,errors}.py` | Enabled spec registry & prerequisite DAG (`TopologicalSorter`), strategy factory | `controller/services/api/test_validate_algorithm_specifications.py`, `controller/services/test_algorithm_execution_strategy_factory.py` |
| `services/exareme3/` | `Exareme3Strategy`, `Exareme3WithAggregationServerStrategy`, `Exareme3AlgorithmFlowEngineInterface`, `Exareme3Controller`, `Exareme3TasksHandler` | `controller/services/test_exareme3_strategy_execution.py` (off-loop run, error translation, dataset-label logs), `controller/services/test_exareme3_aggregation_strategy.py` & `controller/services/test_aggregation_cleanup_on_cancel.py` (configure/cleanup/cancel), `controller/services/test_udf_fanout.py` (fan-out) |
| `services/worker_landscape_aggregator/`, `workers_addresses.py`, `federation_info_logs.py` | `WorkerLandscapeAggregator` (coalesced refresh, compatibility, duplicate drop, `healthcheck()`), `FileWorkersAddresses` / `DNSWorkersAddresses`, 7 audit events | `controller/services/test_cde_level_order.py` |
| `services/rabbitmq/` | `RabbitMQSettings` (`settings.py`), `AnalysisConsumer` & `ReplyCache` (`consumer.py`) | `controller/rabbitmq/test_settings.py`, `controller/rabbitmq/` |
| `worker_client/` | `WorkerClient` (channel cache, `_handle_rpc_error`), `WorkerClientFactory`, `WorkerTasksHandler` | `controller/test_worker_rpc_errors.py`, `test_grpc_recoverability.py` |

## Worker (`exaflow/worker/`)

| Path | Responsibility & Key Symbols | Focused Tests (`tests/standalone_tests/...`) |
| --- | --- | --- |
| `__init__.py`, `config.toml`, `Dockerfile`, `bootstrap.sh` | Config load (`EXAFLOW_WORKER_CONFIG_FILE`), normalizers, PID-1 exec wrapper | `test_worker_image.py`, `test_worker_grpc_message_size.py` |
| `grpc_server.py`, `healthcheck.py` | `WorkerService`, startup DuckDB load, gRPC health `"worker"`, `SIGTERM` (`10s`), probe CLI | `test_worker_sigterm.py`, `test_worker_probes.py`, `test_worker_run_udf_response.py` |
| `utils/duck_db_csv_loader.py`, `utils/logger.py` | Transactional DuckDB rebuild, collision preflight, int-code checks, ContextVar logger | `test_duck_db_csv_loader_types.py`, `test_duck_db_csv_loader_dataset_variables.py`, `test_request_logging.py` |
| `worker_info/` | `duckdb_adapter.py`, `worker_info_db.py`, `worker_info_service.py` (5 metadata/health RPCs) | `test_worker_info_db.py` |
| `exareme3/udf/` | `udf_db.py` (DuckDB -> Arrow), `udf_service.py` (12-stage execution, preprocessing, privacy, error translation) | `exareme3/test_udf_service.py`, `test_udf_db_filters.py` |
| `exareme3/lazy_aggregation/lazy_aggregation.py` | `lazy_agg`, `LazyAggregationClient`, 4-phase AST rewriter, `_LazyTail` | `lazy_aggregation/test_lazy_aggregation_patterns.py`, `lazy_aggregation/test_lazy_aggregation_algorithms.py` |

## Aggregation Server, Clients & Protos

| Path | Responsibility & Key Symbols | Focused Tests (`tests/standalone_tests/...`) |
| --- | --- | --- |
| `exaflow/aggregation_server/` | `server.py` (`AggregationServerServicer`, `AggregationContext`, TTL `86400s`, tombstone cap `1024`), `__init__.py`, `config.toml`, `Dockerfile` | `aggregation_server/` |
| `exaflow/aggregation_clients/` | `BaseAggregationClient`, `ControllerAggregationClient` (`x-aggregation-owner`), `Exareme3UDFAggregationClient` | `aggregation_server/`, `controller/services/test_exareme3_aggregation_strategy.py` |
| `exaflow/protos/` | `worker/worker.proto`, `aggregation_server/aggregation_server.proto`, generated `*_pb2*.py` | `aggregation_server/`, `controller/test_worker_rpc_errors.py` |

## Algorithms (`exaflow/algorithms/`)

| Path | Responsibility & Key Symbols | Focused Tests (`tests/standalone_tests/...`) |
| --- | --- | --- |
| `specifications.py` | `AlgorithmSpecification`, `PreprocessingStepSpecification`, `InputDataSpecification`, `ParameterSpecification`, `PreprocessingOutputsSpecification`, 9 enums | `test_preprocessing_output_specifications.py`, `test_dynamic_preprocessing_output_specifications.py` |
| `utils/` | `inputdata_utils.py` (`Inputdata`), `output_specifications.py`, `pandas_utils.py` (`Int32`/`Int64`) | `test_inputdata_utils_integer_codes.py`, `test_preprocessing_output_specifications.py` |
| `exareme3/utils/` | `algorithm.py`, `preprocessing_step.py`, `registry.py`, `error_translation.py`, `covariate_encoding.py`, `positive_class.py`, `stat_types.py`, `metadata.py`, `metadata_enums.py` | `exareme3/test_error_translation.py`, `exareme3/test_udf_service.py` |
| `exareme3/<domain>/` | 30 algorithms & 13 preprocessing steps (full index: [algorithms-catalog.md](algorithms-catalog.md)) | `exareme3/`, `tests/algorithm_validation_tests/`, `tests/prod_env_tests/` |
| `fedloom/` | Standalone statistical library (full index: [algorithms-catalog.md#fedloom-library-inventory](algorithms-catalog.md#fedloom-library-inventory)) | `fedloom/`, `fedloom_validation/`, `test_fedloom_import_boundary.py`, `test_fedloom_exception_convention.py` |
