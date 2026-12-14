% BFFTC for the displacement fields that the notebooks write to data/bfftc.
% Based on Easy_to_use_TFM_script_example.m from
% https://github.com/CellMicroMechanics/Easy-to-use_TFM_package, which has to be on the MATLAB path.

data_dir = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'data', 'bfftc');
files = dir(fullfile(data_dir, '*_input.mat'));

for f = 1:length(files)
    in_file = fullfile(data_dir, files(f).name);
    input_data = load(in_file);
    dspl = double(input_data.dspl);
    E = double(input_data.young);
    s = double(input_data.poisson);
    [n_sets, n_samples, ~, N, ~] = size(dspl);

    [xx, yy] = ndgrid(0:N-1, 0:N-1);
    pos = [xx(:), yy(:)];

    traction = [];
    displacement = [];
    lambda = zeros(n_sets, n_samples);

    for k = 1:n_sets
        fprintf('%s: set %d of %d\n', files(f).name, k, n_sets);
        for r = 1:n_samples
            ux = squeeze(dspl(k, r, 1, :, :));
            uy = squeeze(dspl(k, r, 2, :, :));
            beta = 1 / double(input_data.noise_var(k, r));

            % as in the example: calculate with E = 1, meshsize = 1 and rescale at the end
            [grid_mat, i_max, j_max, X, fuu, Ftux, Ftuy, u] = fourier_X_u(pos, [ux(:), uy(:)], 1, 1, s, []);
            [L, ~, ~] = optimal_lambda(beta, fuu, Ftux, Ftuy, 1, s, 1, i_max, j_max, X, 1);
            [~, ~, ~, f_n_m, ~, ~] = reg_fourier_TFM(Ftux, Ftuy, L, 1, s, 1, i_max, j_max, grid_mat, 1, 0);

            if isempty(traction)
                traction = zeros(n_sets, n_samples, 2, i_max, j_max, 'single');
                displacement = zeros(n_sets, 2, i_max, j_max, 'single');
            end
            traction(k, r, 1, :, :) = E * f_n_m(:, :, 1);
            traction(k, r, 2, :, :) = E * f_n_m(:, :, 2);
            lambda(k, r) = L;
            if r == 1
                displacement(k, 1, :, :) = u(:, :, 1);
                displacement(k, 2, :, :) = u(:, :, 2);
            end
        end
    end

    save(strrep(in_file, '_input.mat', '_output.mat'), 'traction', 'displacement', 'lambda', '-v7');
end
