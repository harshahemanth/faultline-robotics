"""The split is fixed before collecting the paired ACT evaluation."""

SPLITS = {
    "train": tuple(range(21, 37)),
    "dev": (0, 37, 38, 39),
    "diagnostic": tuple(range(40, 50)),
    "paired": tuple(range(1, 21)),
}
STARTS_HASH = "b9023e5546b239cacb2aaa3c76df3b73c3de6f97500fea5e27a0db9827002a19"
TASK_HASH = "df088984da13131f8332ee0f13a7896c6a97afd02ee5007a42e8fc5e0893571e"
LEROBOT_REV = "059f344f98de95cbe221819b7d62683f9a4a43c6"
LIBERO_REV = "4b893521a57820af3b7aff524bd257db4eee6694"
