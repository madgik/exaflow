from exaflower.algorithms.utils import load_data
from exaflower.algorithms.utils import reply
from flwr.clientapp import ClientApp

app = ClientApp()


@app.train()
def train(message, context):
    table, _, _ = load_data(context, message, "training")
    return reply(message, total=float(table.column(0).to_numpy().sum()))
