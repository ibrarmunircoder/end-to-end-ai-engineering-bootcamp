Initialize UV using the following command:

```bash
# you can specify python of your choice based on the project
uv init --python=3.13.3
```

Install any library/package using UV:

```bash
uv install [[Library or Package Name]]
```

Install dotenv library to load environment variables:

```bash
uv add python-dotenv
```


Install SDK Clients for different LLM providers:
We are going to use these Pythin libraries to actuall APIs of these providers.

```bash
uv add openai groq google-genai
```


### Video 2: Building Streamlit UI Chat Application to interact with LLM providers


Install some dependencies first:

```bash
uv add streamlit pydantic pydantic-settings
```

### Video 3: FAST API to extract LLM execution login from streamlit into separate backend

First, make the apps/api folder a workspace using uv

```bash
cd apps/api
uv init --lib
```

There are multiple ways you can install dependencies specifically for FAST api project:

1- Go inside the apps/api folder and run uv add command from the place where the pyproject.toml file exists
2- Run UV add command from the root of project by specifying the package/workspace name along the command

```bash
uv add --package api fastapi google-genai groq openai pydantic pydantic-settings uvicorn
```

Add the following snipped in the pyproject toml file of api project in order to work that project properly
We will not be running any tests yet but we will do that in the future that's why i have included "tests" in the include array

[tool.uv.sources]
shared = { workspace = true }

[tool.hatch.build.targets.wheel]
packages = ["src/api"]

[tool.hatch.build.targets.sdist]
include = [
    "src/",
    "tests/",
    "README.md",
]
