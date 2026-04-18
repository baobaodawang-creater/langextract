# LangExtract Provider 系统架构分析

本文档深入分析 langextract 的 provider 系统底层机制，帮助开发者理解模型创建流程、插件扩展方式以及优先级决策逻辑。

---

## 一、模型创建调用时序分析

当用户调用 `lx.create_model_from_id("gemini-2.5-flash")` 时，系统经历以下模块和函数调用链。

### 调用时序图

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant LX as langextract.__init__
    participant Fac as factory.py
    participant Prov as providers/__init__.py
    participant Rout as router.py
    participant Builtin as builtin_registry.py
    participant BM as base_model.py

    User->>LX: create_model_from_id("gemini-2.5-flash")
    LX->>LX: __getattr__("factory") [PEP 562 懒加载]
    LX->>Fac: 导入 factory 模块
    
    Fac->>Fac: create_model_from_id(model_id="gemini-2.5-flash")
    Fac->>Fac: ModelConfig(model_id="gemini-2.5-flash", ...)
    Fac->>Fac: create_model(config)
    
    Fac->>Prov: load_builtins_once()
    Prov->>Builtin: 遍历 BUILTIN_PROVIDERS
    Builtin-->>Prov: 返回 patterns + target + priority
    Prov->>Rout: register_lazy(*patterns, target, priority)
    Rout->>Rout: _add_entry(...) [存入 _entries 列表]
    
    Fac->>Prov: load_plugins_once()
    Prov->>Prov: 检查 LANGEXTRACT_DISABLE_PLUGINS
    Prov->>Rout: metadata.entry_points().select(group="langextract.providers")
    Rout-->>Prov: 返回已注册的 entry points
    Prov->>Rout: 对每个插件调用 register()
    
    Fac->>Rout: resolve("gemini-2.5-flash")
    Rout->>Rout: sorted(_entries, key=priority, reverse=True)
    Rout->>Rout: 遍历匹配 pattern.search("gemini-2.5-flash")
    Rout->>Rout: entry.loader() [延迟导入 provider 类]
    Rout-->>Fac: 返回 GeminiLanguageModel 类
    
    Fac->>Fac: _kwargs_with_environment_defaults(...)
    Fac->>BM: provider_class(**kwargs) [实例化]
    BM-->>Fac: 返回 BaseLanguageModel 子类实例
    Fac-->>User: 返回 model 实例
```

### 关键代码片段解析

#### 1. 懒加载机制 (PEP 562)

`langextract/__init__.py` 采用 PEP 562 规范实现懒加载，避免启动时导入所有模块：

```python
# langextract/__init__.py:64-84
_LAZY_MODULES = {
    "annotation": "langextract.annotation",
    "factory": "langextract.factory",
    "providers": "langextract.providers",
    # ...
}

def __getattr__(name: str) -> Any:
  if name in _CACHE:
    return _CACHE[name]
  modpath = _LAZY_MODULES.get(name)
  if modpath is None:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  module = importlib.import_module(modpath)
  # ...
  _CACHE[name] = module
  return module
```

**关键点**：当用户访问 `lx.factory` 时才真正导入模块，减少初始加载时间。

#### 2. 工厂函数入口

`factory.py` 中的 `create_model_from_id` 是用户API的直接入口：

```python
# langextract/factory.py:177-195
def create_model_from_id(
    model_id: str | None = None,
    provider: str | None = None,
    **provider_kwargs: typing.Any,
) -> base_model.BaseLanguageModel:
  """Convenience function to create a model."""
  config = ModelConfig(
      model_id=model_id, provider=provider, provider_kwargs=provider_kwargs
  )
  return create_model(config)
```

**关键点**：将参数封装为 `ModelConfig` dataclass，然后委托给 `create_model()` 处理。

#### 3. 核心创建逻辑

`create_model()` 函数是整个流程的核心协调者：

```python
# langextract/factory.py:103-174
def create_model(
    config: ModelConfig,
    # ...
) -> base_model.BaseLanguageModel | tuple[base_model.BaseLanguageModel, bool]:
  # ...
  providers.load_builtins_once()   # 第142行：加载内置 provider
  providers.load_plugins_once()    # 第143行：加载第三方插件

  try:
    if config.provider:
      provider_class = router.resolve_provider(config.provider)
    else:
      provider_class = router.resolve(config.model_id)  # 第149行：关键解析
  except (ModuleNotFoundError, ImportError) as e:
    raise exceptions.InferenceConfigError(...)

  # ... 环境变量默认值处理 ...
  
  try:
    model = provider_class(**kwargs)  # 第167行：实例化
    return model
  except (ValueError, TypeError) as e:
    raise exceptions.InferenceConfigError(...)
```

**关键点**：
- 第142-143行：确保注册表已填充
- 第149行：通过 `router.resolve()` 查找匹配的 provider 类
- 第167行：使用延迟加载的类进行实例化

---

## 二、第三方 Provider Plugin 开发机制

### Entry Points 注册机制

LangExtract 使用 Python 的 `importlib.metadata.entry_points` 机制实现插件自动发现。

#### 1. pyproject.toml 配置

第三方插件需要在 `pyproject.toml` 中声明 entry point：

```toml
# examples/custom_provider_plugin/pyproject.toml:32-34
[project.entry-points."langextract.providers"]
custom_gemini = "langextract_provider_example:CustomGeminiProvider"
```

**关键点**：
- Group 名称必须是 `"langextract.providers"`
- Value 格式为 `"module.path:ClassName"`

#### 2. 插件加载流程

`providers/__init__.py` 中的 `load_plugins_once()` 负责发现和注册插件：

```python
# langextract/providers/__init__.py:74-142
def load_plugins_once() -> None:
  """Load provider plugins from installed packages."""
  global _plugins_loaded
  if _plugins_loaded:
    return

  # 检查环境变量禁用开关
  if os.environ.get("LANGEXTRACT_DISABLE_PLUGINS", "").lower() in (
      "1", "true", "yes",
  ):
    logging.info("Plugin loading disabled via LANGEXTRACT_DISABLE_PLUGINS")
    _plugins_loaded = True
    return

  load_builtins_once()  # 先确保内置 provider 已注册

  try:
    eps = metadata.entry_points()
    
    # Python 3.10+ API
    if hasattr(eps, "select"):
      provider_eps = eps.select(group="langextract.providers")
    # ... 兼容旧版本 API ...

    for entry_point in provider_eps:
      try:
        provider_class = entry_point.load()  # 第117行：动态加载类
        logging.info("Loaded provider plugin: %s", entry_point.name)

        if hasattr(provider_class, "get_model_patterns"):
          patterns = provider_class.get_model_patterns()
          for pattern in patterns:
            router.register(
                pattern,
                priority=getattr(
                    provider_class,
                    "pattern_priority",
                    20,  # 第128行：插件默认优先级 20
                ),
            )(provider_class)
      except Exception as e:
        logging.warning("Failed to load provider plugin %s: %s", entry_point.name, e)

  except Exception as e:
    logging.warning("Error discovering provider plugins: %s", e)

  _plugins_loaded = True
```

**关键点**：
- 第117行：`entry_point.load()` 触发实际的模块导入
- 第120-130行：检查 `get_model_patterns()` 类方法进行自动注册
- 第128行：插件默认优先级为 20（高于内置 provider 的 10）

### BaseLanguageModel 契约

所有 provider 必须继承 `BaseLanguageModel` 抽象基类，实现核心契约：

```python
# langextract/core/base_model.py:31-180
class BaseLanguageModel(abc.ABC):
  """An abstract inference class for managing LLM inference."""

  def __init__(self, constraint: types.Constraint | None = None, **kwargs: Any):
    """Initializes the BaseLanguageModel with an optional constraint."""
    self._constraint = constraint or types.Constraint()
    self._schema: schema.BaseSchema | None = None
    self._fence_output_override: bool | None = None
    self._extra_kwargs: dict[str, Any] = kwargs.copy()

  @classmethod
  def get_schema_class(cls) -> type[Any] | None:
    """Return the schema class this provider supports."""
    return None

  def apply_schema(self, schema_instance: schema.BaseSchema | None) -> None:
    """Apply a schema instance to this provider."""
    self._schema = schema_instance

  @abc.abstractmethod
  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    """Implements language model inference.
    
    Args:
      batch_prompts: Batch of inputs for inference.
      
    Returns: Batch of Sequence of probable output text outputs, sorted by
      descending score.
    """

  def parse_output(self, output: str) -> Any:
    """Parses model output as JSON or YAML."""
    format_type = getattr(self, 'format_type', types.FormatType.JSON)
    try:
      if format_type == types.FormatType.JSON:
        return json.loads(output)
      else:
        return yaml.safe_load(output)
    except Exception as e:
      raise ValueError(...) from e
```

**契约要点**：

| 方法/属性 | 类型 | 是否必须 | 说明 |
|-----------|------|----------|------|
| `infer()` | 抽象方法 | **必须** | 核心推理方法，返回 `Iterator[Sequence[ScoredOutput]]` |
| `__init__(model_id=..., **kwargs)` | 构造函数 | **必须** | 必须接受 `model_id` 作为关键字参数 |
| `parse_output()` | 普通方法 | 可选 | 默认实现支持 JSON/YAML 解析 |
| `get_schema_class()` | 类方法 | 可选 | 返回自定义 schema 类，用于结构化输出 |
| `apply_schema()` | 普通方法 | 可选 | 运行时应用 schema 约束 |
| `get_model_patterns()` | 类方法 | 可选 | 插件自动注册时调用，返回 pattern 列表 |
| `pattern_priority` | 类属性 | 可选 | 注册优先级，默认 20 |

### 自定义 Provider 示例

参考 `examples/custom_provider_plugin/` 目录下的完整示例：

```python
# examples/custom_provider_plugin/langextract_provider_example/provider.py:31-51
@router.register(
    r'^gemini',  # Matches Gemini model IDs
)
@dataclasses.dataclass(init=False)
class CustomGeminiProvider(base_model.BaseLanguageModel):
  """Example custom LangExtract provider implementation."""

  model_id: str
  api_key: str | None
  temperature: float
  # ...

  def __init__(
      self,
      model_id: str = 'gemini-2.5-flash',
      api_key: str | None = None,
      temperature: float = 0.0,
      **kwargs: Any,
  ) -> None:
    super().__init__()
    # ... 初始化逻辑 ...

  @classmethod
  def get_schema_class(cls) -> type[core_schema.BaseSchema] | None:
    return custom_schema.CustomProviderSchema

  def infer(
      self, batch_prompts: Sequence[str], **kwargs: Any
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    # ... 实际推理实现 ...
    for prompt in batch_prompts:
      response = self._client.models.generate_content(...)
      output = response.text.strip()
      yield [types.ScoredOutput(score=1.0, output=output)]
```

---

## 三、Priority 字段的决策场景

### Priority 定义位置

`patterns.py` 集中管理所有内置 provider 的优先级配置：

```python
# langextract/providers/patterns.py:21-64
# Gemini provider patterns
GEMINI_PATTERNS = (r'^gemini',)
GEMINI_PRIORITY = 10

# OpenAI provider patterns
OPENAI_PATTERNS = (
    r'^gpt-4',
    r'^gpt4\.',
    r'^gpt-5',
    r'^gpt5\.',
)
OPENAI_PRIORITY = 10

# Ollama provider patterns
OLLAMA_PATTERNS = (
    r'^gemma',      # gemma2:2b
    r'^llama',      # llama3.2:1b
    r'^mistral',    # mistral:7b
    r'^deepseek',   # deepseek-coder-v2
    # ... 更多 patterns
)
OLLAMA_PRIORITY = 10
```

**关键点**：所有内置 provider 默认优先级为 **10**。

### Priority 生效机制

`router.py` 的 `resolve()` 函数是优先级决策的核心：

```python
# langextract/providers/router.py:138-166
@functools.lru_cache(maxsize=128)
def resolve(model_id: str) -> type[base_model.BaseLanguageModel]:
  """Resolve a model ID to a provider class."""
  # Providers should be loaded by the caller
  
  # 第154行：关键！按优先级降序排序
  sorted_entries = sorted(_entries, key=lambda e: e.priority, reverse=True)

  # 第156-158行：按优先级顺序匹配
  for entry in sorted_entries:
    if any(pattern.search(model_id) for pattern in entry.patterns):
      return entry.loader()  # 返回第一个匹配的

  # 无匹配时抛出异常
  available_patterns = [str(p.pattern) for e in _entries for p in e.patterns]
  raise exceptions.InferenceConfigError(
      f"No provider registered for model_id={model_id!r}...",
  )
```

**核心逻辑**：
1. **第154行**：`sorted(..., reverse=True)` 表示**高优先级在前**
2. **第156-158行**：按排序后的顺序遍历，**第一个匹配即返回**
3. 这意味着：**优先级高的 provider 有优先匹配权**

### Priority 决策场景分析

#### 场景1：插件覆盖内置 Provider

这是最常见的使用场景。测试代码清晰展示了这一机制：

```python
# tests/provider_plugin_test.py:217-247
def test_plugin_priority_override_core_provider(self):
  """Plugin with higher priority should override core provider on conflicts."""
  
  lx.providers.registry.clear()
  lx.providers._plugins_loaded = False

  def _ep_load():
    # 插件注册 priority=50，远高于内置的 10
    @lx.providers.registry.register(r"^gemini", priority=50)
    class OverrideGemini(base_model.BaseLanguageModel):
      def infer(self, batch_prompts, **kwargs):
        return [[types.ScoredOutput(score=1.0, output="override")]]
    return OverrideGemini

  # ... 模拟 entry point 加载 ...

  # Core gemini registers with priority 10
  # Our plugin registered with priority 50; it should win.
  resolved = lx.providers.registry.resolve("gemini-2.5-flash")
  self.assertEqual(resolved.__name__, "OverrideGemini")  # 断言通过
```

**决策过程**：
| Provider | Pattern | Priority | 排序位置 |
|----------|---------|----------|----------|
| OverrideGemini (插件) | `^gemini` | 50 | 第1位 |
| GeminiLanguageModel (内置) | `^gemini` | 10 | 第2位 |

当 `model_id="gemini-2.5-flash"` 时：
1. 首先检查 `OverrideGemini`，pattern `^gemini` 匹配成功
2. **直接返回**，不再检查内置的 `GeminiLanguageModel`

#### 场景2：同一 Provider 内部多 Pattern 优先级

注意：**priority 是 provider 级别的，不是 pattern 级别的**。

```python
# 内置 Ollama provider 有多个 patterns，但共享同一个 priority
OLLAMA_PATTERNS = (
    r'^gemma',
    r'^llama', 
    r'^mistral',
    r'^deepseek',  # 注意这个 pattern
    # ...
)
OLLAMA_PRIORITY = 10
```

如果有两个 provider 都能匹配同一个 `model_id`：

```python
# 假设场景
@router.register(r'^deepseek', priority=10)   # Ollama
class OllamaLanguageModel(...): pass

@router.register(r'^deepseek-coder', priority=20)  # 假设的专用 provider
class DeepSeekCoderLanguageModel(...): pass
```

当 `model_id="deepseek-coder-v2"` 时：

| Provider | Pattern | Priority | 是否匹配 |
|----------|---------|----------|----------|
| DeepSeekCoderLanguageModel | `^deepseek-coder` | 20 | ✅ 匹配 |
| OllamaLanguageModel | `^deepseek` | 10 | ✅ 也匹配 |

**决策结果**：`DeepSeekCoderLanguageModel` 胜出，因为优先级 20 > 10。

#### 场景3：相同 Priority 时的行为

当多个 provider 优先级相同时，行为取决于**注册顺序**：

```python
# router.py:154-158
sorted_entries = sorted(_entries, key=lambda e: e.priority, reverse=True)

for entry in sorted_entries:
  if any(pattern.search(model_id) for pattern in entry.patterns):
    return entry.loader()
```

`sorted()` 是**稳定排序**，相同优先级的条目保持它们在 `_entries` 列表中的原始顺序。

**注册顺序**：
1. 内置 provider 在 `load_builtins_once()` 中注册（按 `BUILTIN_PROVIDERS` 列表顺序）
2. 第三方插件在 `load_plugins_once()` 中注册（按 entry points 发现顺序）

**内置注册顺序**（来自 `builtin_registry.py`）：

```python
# langextract/providers/builtin_registry.py:35-51
BUILTIN_PROVIDERS: list[ProviderConfig] = [
    {  # 第1个：Gemini
        'patterns': patterns.GEMINI_PATTERNS,
        'target': 'langextract.providers.gemini:GeminiLanguageModel',
        'priority': patterns.GEMINI_PRIORITY,  # 10
    },
    {  # 第2个：Ollama
        'patterns': patterns.OLLAMA_PATTERNS,
        'target': 'langextract.providers.ollama:OllamaLanguageModel',
        'priority': patterns.OLLAMA_PRIORITY,  # 10
    },
    {  # 第3个：OpenAI
        'patterns': patterns.OPENAI_PATTERNS,
        'target': 'langextract.providers.openai:OpenAILanguageModel',
        'priority': patterns.OPENAI_PRIORITY,  # 10
    },
]
```

### Priority 最佳实践建议

| 场景 | 推荐 Priority | 说明 |
|------|--------------|------|
| 内置 provider | 10 | 系统默认值 |
| 第三方通用插件 | 20 | 可以覆盖内置 |
| 专用/定制插件 | 50-100 | 明确覆盖通用实现 |
| 测试用 mock | 100+ | 确保测试时优先使用 |
| 需要被覆盖的 fallback | 0 或负数 | 最后才尝试 |

---

## 四、关键模块关系总览

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户代码层                                  │
│  lx.create_model_from_id("gemini-2.5-flash")                    │
│  lx.factory.create_model(config)                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      工厂层 (factory.py)                          │
│  - ModelConfig dataclass                                          │
│  - create_model_from_id() 入口                                    │
│  - create_model() 核心协调                                         │
│  - _kwargs_with_environment_defaults() 环境变量处理               │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌───────────────────────┐         ┌───────────────────────────────┐
│  注册层 (providers/)   │         │    路由层 (router.py)          │
│                       │         │                               │
│  - __init__.py        │         │  - _Entry dataclass           │
│    - load_builtins_once()       │  - _entries 列表               │
│    - load_plugins_once()        │  - register_lazy() 延迟注册    │
│  - builtin_registry.py │         │  - register() 装饰器注册       │
│    - BUILTIN_PROVIDERS │         │  - resolve() 优先级匹配        │
│  - patterns.py         │         │  - resolve_provider() 按名查找  │
│    - GEMINI_PRIORITY=10│         │                               │
│    - OLLAMA_PATTERNS   │         └───────────────────────────────┘
└───────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    实现层 (base_model.py)                         │
│                                                                   │
│  BaseLanguageModel (ABC)                                          │
│  ├── infer() [abstract] - 核心推理方法                            │
│  ├── parse_output() - JSON/YAML 解析                              │
│  ├── get_schema_class() - 可选 schema 支持                        │
│  ├── apply_schema() - 运行时 schema 应用                          │
│  └── requires_fence_output - 输出格式判断                          │
│                                                                   │
│  具体实现:                                                         │
│  ├── GeminiLanguageModel    (gemini.py)                          │
│  ├── OllamaLanguageModel    (ollama.py)                          │
│  ├── OpenAILanguageModel    (openai.py)                          │
│  └── CustomProvider         (第三方插件)                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 五、引用文件汇总

本文档引用了以下源代码文件（共 7 个不同文件）：

| 文件路径 | 行号 | 说明 |
|----------|------|------|
| `langextract/__init__.py` | 64-84 | PEP 562 懒加载机制 |
| `langextract/factory.py` | 177-195 | `create_model_from_id` 入口函数 |
| `langextract/factory.py` | 103-174 | `create_model` 核心逻辑 |
| `langextract/providers/__init__.py` | 74-142 | `load_plugins_once` 插件加载 |
| `langextract/core/base_model.py` | 31-180 | `BaseLanguageModel` 抽象基类 |
| `langextract/providers/patterns.py` | 21-64 | Priority 常量定义 |
| `langextract/providers/router.py` | 138-166 | `resolve()` 优先级匹配逻辑 |
| `examples/custom_provider_plugin/pyproject.toml` | 32-34 | Entry point 配置示例 |
| `tests/provider_plugin_test.py` | 217-247 | 优先级覆盖测试用例 |
| `langextract/providers/builtin_registry.py` | 35-51 | 内置 provider 注册顺序 |
