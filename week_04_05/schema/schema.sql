-- Test cases for forward inference of modules from
-- transformers.models.qwen3.modeling_qwen3, used to check CUDA reimplementations.
-- Only random-weight module tests are stored here. Real-checkpoint tests compare
-- against Hugging Face at run time and are not stored.

-- One initialized module: a class name plus its saved random weights.
-- Several test cases can share one module.
CREATE TABLE IF NOT EXISTS module (
    id         INTEGER PRIMARY KEY,
    class_name TEXT NOT NULL,  -- a class or function name from modeling_qwen3, e.g. 'Qwen3MLP', 'eager_attention_forward'
    weights    BLOB NOT NULL   -- safetensors of state_dict(); empty bundle if no weights
) STRICT;

-- Scalar arguments used to build the module: Qwen3Config fields and other __init__
-- arguments in one namespace (a name in the __init__ signature is passed directly,
-- any other name goes to Qwen3Config).
-- The generator stores every scalar the module's computation uses, including values
-- that came from defaults, so the CUDA side never depends on Hugging Face defaults.
-- Settings such as use_cache are Qwen3Config fields and are stored here too.
-- Exactly one value column is set (Qwen3Config rejects 0/1 for bool fields, hence bool_value).
CREATE TABLE IF NOT EXISTS module_arg (
    module_id  INTEGER NOT NULL REFERENCES module(id),
    name       TEXT NOT NULL,  -- e.g. 'hidden_size', 'rms_norm_eps', 'layer_idx'
    bool_value INTEGER CHECK (bool_value IN (0, 1)),
    int_value  INTEGER,
    real_value REAL,
    text_value TEXT,
    PRIMARY KEY (module_id, name),
    CHECK ((bool_value IS NOT NULL) + (int_value IS NOT NULL) + (real_value IS NOT NULL) + (text_value IS NOT NULL) = 1)
) STRICT;

-- One forward call of a module and its expected result.
-- inputs:  safetensors of the tensor arguments of forward(), keyed by argument name;
--          tuple elements as 'name.0', 'name.1'.
--          An argument absent from the bundle is not passed, so its default applies.
-- outputs: safetensors of the return value; tuple elements as '0', '1' (a bare tensor
--          is stored as '0'), ModelOutput fields by field name. None entries are omitted.
CREATE TABLE IF NOT EXISTS test_case (
    id        INTEGER PRIMARY KEY,
    module_id INTEGER NOT NULL REFERENCES module(id),
    inputs    BLOB NOT NULL,
    outputs   BLOB NOT NULL
) STRICT;
