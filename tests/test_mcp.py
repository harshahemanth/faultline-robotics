"""The official MCP client talks to a separate stdio process, including failed calls."""

import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import pytest

from faultline_robotics import save
from faultline_robotics.demo import example

ROOT = Path(__file__).resolve().parents[1]


async def exercise(root, simulation):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-m", "faultline_robotics.cli", "mcp", "--root", str(root)]
    if simulation:
        args.append("--allow-sim")
    # The stdio client filters its environment. Forward only coverage's child config.
    env = {"PYTHONPATH": str(ROOT / "src")}
    if "COVERAGE_PROCESS_CONFIG" in os.environ:
        env["COVERAGE_PROCESS_CONFIG"] = os.environ["COVERAGE_PROCESS_CONFIG"]
    params = StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT), env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tools = {tool.name for tool in (await session.list_tools()).tools}
        read = {"list_scenarios", "inspect_failure", "compare_models", "get_evidence"}
        write = {"run_evaluation", "create_regression_test", "verify_fix"}
        assert tools == (read | write if simulation else read)

        async def call(name, **params):
            result = await session.call_tool(name, params)
            assert not result.isError, result.content
            return result.structuredContent

        listed = await call("list_scenarios")
        assert "fail" in {i["id"] for i in listed["items"]}
        assert (await call("inspect_failure", recording="fail"))["first_observed"]["step"] == 42
        window = (await call("get_evidence", recording="fail", radius=1))["movement"]
        assert window == [[41, 0.0], [42, 25.0], [43, 25.0]]
        compared = await call("compare_models", baseline="pass", candidate="fail")
        assert compared["counts"]["regressed"] == 1
        assert (
            await session.call_tool(
                "compare_models", {"baseline": "pass", "candidate": "fail", "offset": -1}
            )
        ).isError
        assert (await session.call_tool("get_evidence", {"recording": "../private"})).isError
        assert (
            await session.call_tool("compare_models", {"candidate": "fail", "baseline": "/etc"})
        ).isError
        if simulation:
            initial = await call("run_evaluation", controller="bump")
            assert initial["verdict"] == "FAIL"
            test = await call("create_regression_test", recording=initial["recording"])
            fixed = await call("verify_fix", test=test["test"], controller="lift")
            assert fixed["verified_fix"]
            assert fixed["comparison"]["verdict"] == "PASS"
            failed = await call("verify_fix", test=test["test"], controller="bump")
            assert not failed["verified_fix"]
            assert (
                await session.call_tool("run_evaluation", {"controller": "not-a-controller"})
            ).isError
        else:
            assert not (root / "generated").exists()


@pytest.mark.parametrize("simulation", [False, True])
def test_mcp_process(tmp_path, simulation):
    pytest.importorskip("mcp")
    if simulation and importlib.util.find_spec("mujoco") is None:
        pytest.skip("MuJoCo needed for write tools")
    save(example("clean"), tmp_path / "pass")
    save(example("transient"), tmp_path / "fail")
    asyncio.run(asyncio.wait_for(exercise(tmp_path, simulation), timeout=60))
