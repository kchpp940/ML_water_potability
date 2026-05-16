import json
import argparse

import requests
import numpy as np

from modeling.data_utils import WaterPotabilityDataLoader
from config import settings


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def send_post_request(ARGS):
    water_pot_dataset = WaterPotabilityDataLoader(ARGS.file_csv)
    water_pot_dataset.read_csv_file()
    water_pot_dataset.split_data()
    list_cols = water_pot_dataset.df_csv.columns[:-1]
    X_test, Y_test = water_pot_dataset.get_data_from_data_frame(which_set="test")
    print(X_test.shape)

    url = f"http://{ARGS.host}:{ARGS.port}/predict"
    print(f"POST endpoint: {url}")

    headers = {"Content-type": "application/json"}

    for i in range(0, ARGS.num_requests):
        list_values = list(X_test[i, :])
        encoded_data = dict(zip(list_cols, list_values))
        print(encoded_data)
        result = requests.post(url, data=json.dumps(encoded_data), headers=headers)
        print(f"{json.loads(result.text)} \n")
    return


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Batch test the API with samples from the dataset CSV file",
    )

    parser.add_argument(
        "--host",
        default=settings.host,
        type=str,
        help="Server host",
    )
    parser.add_argument(
        "--port",
        default=settings.port,
        type=int,
        help="Server port",
    )
    parser.add_argument(
        "--file_csv",
        default=settings.dataset_path,
        type=str,
        help="full path to dataset csv file",
    )
    parser.add_argument(
        "--num_requests",
        default=20,
        type=int,
        help="number of post requests to send",
    )

    ARGS, unparsed = parser.parse_known_args()
    send_post_request(ARGS)

    return


if __name__ == "__main__":
    main()
