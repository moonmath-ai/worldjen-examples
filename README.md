# WorldJen Examples

Example scripts for evaluating video generation models with [WorldJen](https://www.worldjen.com).

## Setup

1. Create a WorldJen account at [worldjen.com](https://www.worldjen.com)
2. Create an API key in **Settings > API Keys**
3. Export your API key:

```sh
export WORLDJEN_API_KEY=your-api-key-here
```

4. Install the SDK and example dependencies:

```sh
pip install worldjen
pip install -r requirements.txt
```

5. Run an example:

```sh
python run_ltx_single_dimension.py
```

## Examples

| Script | Description |
|--------|-------------|
| `run_ltx_single_dimension.py` | Generate and evaluate videos with [LTX-2](https://huggingface.co/Lightricks/LTX-2) on a single dimension (`DYNAMIC_DEGREE`) |

See the [full tutorial](https://www.worldjen.com/tutorial-ltx2) for a step-by-step walkthrough.
