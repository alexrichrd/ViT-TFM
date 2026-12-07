"""
# This is the implementation of the data-generating process given in https://gitlab.tu-dortmund.de/cmt/kierfeld/mltfm.
# The code has been modified to parallelize the time-consuming sampling procedure.
"""

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tables
from scipy.special import ellipe, ellipk
from tqdm import tqdm


def cart2pol(x, y):
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)


def pol2cart(rho, phi):
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    return (x, y)


def inCircle(X, Y, x, y, r):
    return (X - x) ** 2 + (Y - y) ** 2 <= r**2


class EventGenerator:
    def __init__(self, params):
        self.params = params
        self.displacement_mesh = self.generate_mesh(0, 1, 0, 1, params["resolutionX"])
        self.force_mesh = self.generate_mesh(0, 1, 0, 1, params["resolutionY"])
        self.E = 1000
        self.f_res = 1 / (self.params["resolutionY"] - 1)
        self.num_generator = params["num_generator"]
        self.out_dir = params["out_dir"]

    def generate_mesh(self, left, right, front, back, resolution):
        X, Y = np.meshgrid(
            np.linspace(left, right, resolution), np.linspace(front, back, resolution)
        )
        mesh = np.array(
            [[(X[i][j], Y[i][j]) for j in range(len(X[i]))] for i in range(len(X))]
        )
        return mesh

    def write_PointForces(self, PointForces):
        self.data_forces.append(np.array([PointForces]))

    def write_Displacement(self, displacement):
        self.data_disp.append(np.array([displacement]))

    def min_dist(self, PF, point, R):
        return np.min(
            np.sqrt((PF.x_coord - point[0]) ** 2 + (PF.y_coord - point[1]) ** 2) - 2 * R
        )

    def generate_PointForces(self):
        counter = 0
        PointForceSegmentation = np.zeros(
            (self.params["resolutionY"], self.params["resolutionY"])
        )
        PointForceMesh = np.zeros(
            (self.params["resolutionY"], self.params["resolutionY"], 2)
        )
        PointForces = pd.DataFrame(
            {"x_coord": [], "y_coord": [], "force": [], "gamma": [], "radius": []}
        )
        while counter < np.random.uniform(10, 50):
            R = np.random.uniform(0.01, 0.05)
            point = np.random.uniform(0 + R + 0.05, 1 - R - 0.05, 2)
            force = np.random.uniform(
                self.params["traction_min"], self.params["traction_max"]
            )
            force = force / self.E
            gamma = np.random.uniform(0, 2 * np.pi)
            if counter == 0 or self.min_dist(PointForces, point, R) > 0.001:
                force_hook = pd.DataFrame.from_records(
                    [
                        {
                            "x_coord": point[0],
                            "y_coord": point[1],
                            "force": force,
                            "gamma": gamma,
                            "radius": R,
                        }
                    ]
                )
                PointForces = pd.concat([PointForces, force_hook])
                x_f, y_f = pol2cart(force, gamma)
                PointForceSeg_temp = np.where(
                    inCircle(
                        self.force_mesh[:, :, 0],
                        self.force_mesh[:, :, 1],
                        point[0],
                        point[1],
                        R,
                    ),
                    counter + 1,
                    0,
                )
                PointForceMesh[
                    inCircle(
                        self.force_mesh[:, :, 0],
                        self.force_mesh[:, :, 1],
                        point[0],
                        point[1],
                        R,
                    )
                ] += np.array([x_f, y_f])
                PointForceSegmentation += PointForceSeg_temp
                counter += 1

        return PointForceSegmentation, PointForceMesh, PointForces

    def generate_displacement(self, PointForces):
        raise NotImplementedError

    def generate(self, event_num):
        atom = tables.Float64Atom()
        f_data_disp = tables.open_file(
            f"{self.out_dir}/dspl_{self.num_generator}.h5",
            mode="w",
        )

        self.data_disp = f_data_disp.create_earray(
            f_data_disp.root,
            "data",
            atom,
            (0, self.params["resolutionX"], self.params["resolutionY"], 2),
        )
        f_data_forces = tables.open_file(
            f"{self.out_dir}/trac_{self.num_generator}.h5",
            mode="w",
        )
        self.data_forces = f_data_forces.create_earray(
            f_data_forces.root,
            "data",
            atom,
            (0, self.params["resolutionX"], self.params["resolutionY"], 3),
        )

        for i in tqdm(range(event_num)):
            PointForceSegmentation, PointForceMesh, PointForces = (
                self.generate_PointForces()
            )
            PointForceInfo = np.dstack((PointForceMesh, PointForceSegmentation))
            displacement = self.generate_displacement(PointForces)
            self.write_PointForces(PointForceInfo)
            self.write_Displacement(displacement)
        f_data_disp.close()
        f_data_forces.close()


class AnalyticalEventGenerator(EventGenerator):
    def analytical(self, point, traction, R):
        p0 = traction[0]
        gamma = traction[1]
        r, theta = cart2pol(point[0], point[1])
        if r < R:
            if r < 1e-4:
                N1 = 2 * np.pi
                N2 = np.pi
                N3 = 0
                N4 = np.pi
            zeta1 = r**2 / R**2
            E0 = ellipe(zeta1)
            K0 = ellipk(zeta1)
            N1 = 4 * E0
            N2 = (4 * np.cos(2 * theta) * ((r**2 + R**2) * E0 + (r**2 - R**2) * K0)) / (
                3 * r**2
            ) + 4 * np.sin(theta) ** 2 * E0
            N3 = (
                2
                * np.sin(2 * theta)
                * ((r**2 - 2 * R**2) * E0 + 2 * (R**2 - r**2) * K0)
            ) / (3 * r**2)
            N4 = 4 * np.cos(theta) ** 2 * E0 - (
                4 * np.cos(2 * theta) * ((r**2 + R**2) * E0 + (r**2 - R**2) * K0)
            ) / (3 * r**2)
        else:
            zeta2 = R**2 / r**2
            E0 = ellipe(zeta2)
            K0 = ellipk(zeta2)
            N1 = (4 * (r**2 * E0 + (R**2 - r**2) * K0)) / (r * R)
            N2 = (
                (6 * r**2 - 2 * (r**2 - 2 * R**2) * np.cos(2 * theta)) * E0
                + 2 * (r**2 - R**2) * (np.cos(2 * theta) - 3) * K0
            ) / (3 * r * R)
            N3 = (
                2 * np.sin(2 * theta) * ((r**2 - 2 * R**2) * E0 + (R**2 - r**2) * K0)
            ) / (3 * r * R)
            N4 = (
                (6 * r**2 + 2 * (r**2 - 2 * R**2) * np.cos(2 * theta)) * E0
                - 2 * (r**2 - R**2) * (np.cos(2 * theta) + 3) * K0
            ) / (3 * r * R)
        ux = (
            R
            * (1 + self.params["nu"])
            / (np.pi)
            * (
                ((1 - self.params["nu"]) * N1 + self.params["nu"] * N2)
                * p0
                * np.cos(gamma)
                - self.params["nu"] * N3 * p0 * np.sin(gamma)
            )
        )
        uy = (
            R
            * (1 + self.params["nu"])
            / (np.pi)
            * (
                -self.params["nu"] * N3 * p0 * np.cos(gamma)
                + ((1 - self.params["nu"]) * N1 + self.params["nu"] * N4)
                * p0
                * np.sin(gamma)
            )
        )
        return ux, uy

    def generate_displacement(self, PointForces):
        displacement = np.zeros(
            (len(self.displacement_mesh), len(self.displacement_mesh[0]), 2)
        )
        for index, row in PointForces.iterrows():
            trafo = np.array([-row.x_coord, -row.y_coord])
            force = np.array([row.force, row.gamma])
            displacement += np.array(
                [
                    [
                        self.analytical(
                            self.displacement_mesh[i][j] + trafo, force, row.radius
                        )
                        for j in range(len(self.displacement_mesh[i]))
                    ]
                    for i in range(len(self.displacement_mesh))
                ]
            )
        return displacement


SEED_OFFSETS = {"training": 0, "validation": 100, "test": 300}


def start_data_generator(
    resolution, samples_per_generator, num_generator, use, out_dir
):
    print(f"Process {num_generator} has started")
    np.random.seed(SEED_OFFSETS[use] + num_generator)
    Gen = AnalyticalEventGenerator(
        {
            "resolutionX": resolution,
            "resolutionY": resolution,
            "traction_min": 0,
            "traction_max": 500,
            "nu": 0.49,
            "num_generator": num_generator,
            "out_dir": out_dir,
        }
    )
    Gen.generate(samples_per_generator)


def aggregate_hdf5_files(out_dir, prefix, name, key):
    h5files = sorted(f for f in os.listdir(out_dir) if f.startswith(prefix))

    with h5py.File(f"{out_dir}/{h5files[0]}", "r") as f_src:
        shape = f_src["data"].shape

    with h5py.File(f"{out_dir}/{name}", "w") as f_dst:
        dset = f_dst.create_dataset(key, shape=(len(h5files),) + shape, dtype="f8")

        for i, filename in enumerate(h5files):
            print(filename)
            with h5py.File(f"{out_dir}/{filename}", "r") as f_src:
                dset[i] = f_src["data"]


def generate_data_in_parallel(resolution, samples, num_processes, use, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pool = mp.Pool(processes=num_processes)
    samples_per_generator = samples // num_processes
    results = [
        pool.apply_async(
            start_data_generator,
            args=(resolution, samples_per_generator, i, use, out_dir),
        )
        for i in range(1, num_processes + 1)
    ]
    pool.close()
    pool.join()
    for result in results:
        result.get()  # re-raise errors from worker processes


def main():
    parser = argparse.ArgumentParser(
        description="Generate artificial displacement and traction fields"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Output is written to <data_dir>/<use>/",
    )
    parser.add_argument(
        "--use",
        type=str,
        choices=["training", "validation", "test"],
        default="test",
        help="Data split, determines the random seeds",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Total number of samples "
        "(thesis: 25000 training, 3000 validation, 100 test)",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=10,
        help="Number of parallel generator processes",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=104,
        help="Side length of the square displacement and traction fields",
    )
    args = parser.parse_args()

    out_dir = Path(args.data_dir) / args.use
    generate_data_in_parallel(
        resolution=args.resolution,
        samples=args.samples,
        num_processes=args.processes,
        use=args.use,
        out_dir=out_dir,
    )
    aggregate_hdf5_files(out_dir, "dspl", "allDisplacements.h5", "dspl")
    aggregate_hdf5_files(out_dir, "trac", "allTractions.h5", "trac")


if __name__ == "__main__":
    main()
