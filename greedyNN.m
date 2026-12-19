clear
clc
close all

%% ==============================================================
% COMMAND WINDOW LOGGING
% ==============================================================

logFile = 'output_NN.txt';

% Remove any previous log file
if exist(logFile, 'file')
    delete(logFile);
end

% Start recording Command Window output
diary(logFile);

%% ==============================================================
% DATA LOADING
% ==============================================================

% NOTE:
% - Column 1: time stamps
% - Column 2: oracle signal (Video)
% - Columns 3:end: sensor signals (vehicle classes)

%Sensors = readtable('DatiTest.csv');        % Binary version
Sensors = readtable('DatiTest_ClasseVeic.csv'); % Multi-class version

Time_stamps = table2array(Sensors(:,1));
Video       = table2array(Sensors(:,2));     % Oracle (ground truth)
Sensors     = table2array(Sensors(:,3:end)); % Sensor measurements

numSensors = size(Sensors,2);

%% --------------------------------------------------------------
% Select a time window from the dataset
% --------------------------------------------------------------
% The dataset is divided into blocks of length T_0.
% kk selects which block to analyze.

T_0 = 10*3600;   % 2 hours expressed in seconds
kk  = 0;        % block index (0-based logic shifted by 1)

tm_x = 1 + kk*T_0;      % initial time index for oracle
tM_x = T_0 + kk*T_0;    % final time index for oracle

% For sensors, initially assume same window
tm_y = tm_x * ones(numSensors,1);
tM_y = tM_x * ones(numSensors,1);

%% ==============================================================
% DETRENDING (SYSTEMATIC LAG ESTIMATION)
% ==============================================================

% --------------------------------------------------------------
% Sanity check: verify overlapping intervals exist
% --------------------------------------------------------------

parfor n = 1:numSensors

    tm = max(tm_x, tm_y(n));
    tM = min(tM_x, tM_y(n));

    % If no overlap, systematic lag cannot be estimated
    if tM <= tm
        error('Bad data selection on Sensor %d\n', n);
    end
end

% --------------------------------------------------------------
% Estimate systematic lag mu(n) for each sensor
% --------------------------------------------------------------
% mu(n) aligns sensor n to the oracle using a
% penalized Hamming-distance criterion.

mu = zeros(numSensors,1);

parfor n = 1:numSensors
    mu(n) = estimate_lag_hh( ...
        Video, tm_x, tM_x, ...
        Sensors(:,n), tm_y(n), tM_y(n));
end

%% --------------------------------------------------------------
% Build detrended (aligned) signals
% --------------------------------------------------------------
% After estimating mu(n), we shift each sensor accordingly
% and compute the common overlapping interval.

tm_yD = tm_y - mu;
tM_yD = tM_y - mu;

% Enforce valid bounds
parfor n = 1:numSensors
    if tm_yD(n) < tm_y(n)
        tm_yD(n) = tm_y(n);
    end
    if tM_yD(n) > tM_y(n)
        tM_yD(n) = tM_y(n);
    end
end

% Global common time window across oracle and all sensors
tm = max([tm_x; tm_yD]);
tM = min([tM_x; tM_yD]);

T = tM - tm + 1;    % Effective aligned signal length

% Allocate aligned signals
x = zeros(T,1);               % Oracle (aligned)
y = zeros(T,numSensors);      % Sensors (aligned)

% Build aligned sequences
for t = tm:tM

    k = t - tm + 1;   % Local index

    x(k) = Video(t);

    for n = 1:numSensors
        y(k,n) = Sensors(t + mu(n), n);
    end
end

% Store estimated shifts
shifts = mu';
shifts

%% ==============================================================
% MODEL SELECTION OVER TEMPORAL WINDOW Δ
% ==============================================================

% Δ defines the maximum admissible delay between oracle and sensor
DeltaMax = 30;

criterion_score = zeros(DeltaMax, numSensors);
models = cell(DeltaMax,1);

for Delta = 0:DeltaMax

    logL  = zeros(numSensors,1);
    model = struct();

    %% ----------------------------------------------------------
    % Estimate θ_V (oracle activity probability)
    % ----------------------------------------------------------
    % θ_V = probability that at least one oracle event
    % occurs within ±Δ around time k.

    thetaV_hat = 0;

    for k = 1:T
        for d = -Delta:Delta

            kd = k + d;

            if kd >= 1 && kd <= T && chi(x(kd))
                thetaV_hat = thetaV_hat + 1;
                break;  % stop at first detection
            end
        end
    end

    thetaV_hat = thetaV_hat / T;

    %% ----------------------------------------------------------
    % Per-sensor parameter estimation
    % ----------------------------------------------------------

    for n = 1:numSensors

        % ------------------------------------------------------
        % Estimate delay kernel π_i(d) and false positive rate
        % ------------------------------------------------------

        r_xy_num = zeros(2*Delta+1,1);
        r_xy_den = zeros(2*Delta+1,1);

        thetaFP_num = 0;
        thetaFP_den = 0;

        for k = 1:T

            % Identify oracle detections within the temporal window
            oracle_window = false(2*Delta+1,1);

            for d = -Delta:Delta

                kd = k + d;

                if kd >= 1 && kd <= T && chi(x(kd))
                    oracle_window(d+Delta+1) = true;
                end
            end

            % No oracle detection in the window:
            % estimate the false positive rate
            if ~any(oracle_window)

                thetaFP_den = thetaFP_den + 1;

                if chi(y(k,n))
                    thetaFP_num = thetaFP_num + 1;
                end

            % Exactly one oracle detection in the window:
            % estimate the conditional detection probability at that delay
            elseif sum(oracle_window) == 1

                d = find(oracle_window);

                r_xy_den(d) = r_xy_den(d) + 1;

                if chi(y(k,n))
                    r_xy_num(d) = r_xy_num(d) + 1;
                end
            end
        end

        % Estimate false positive rate
        if thetaFP_den > 0
            thetaFP_hat = thetaFP_num / thetaFP_den;
        else
            thetaFP_hat = 0.00001;
        end

        thetaFP_hat = max(min(thetaFP_hat,0.99999),0.00001);

        % Estimate conditional detection probabilities π_i(d)
        pi_hat = zeros(2*Delta+1,1);
        for d = -Delta:Delta
            idx = d+Delta+1;
            if r_xy_den(idx) ~= 0
                pi_hat(idx) = r_xy_num(idx) / r_xy_den(idx);
            end
        end


        %% ------------------------------------------------------
        % Log-likelihood computation
        %% ------------------------------------------------------
        % Compute:
        %   p = Pr(Y(k)=0 | X, Δ)
        % and accumulate log-likelihood.

        q = ones(T,1);
        z = ones(T,1);

        for k = 1:T
            for d = -Delta:Delta

                kd = k + d;

                if kd >= 1 && kd <= T
                    z(k) = z(k) * (1 - chi(x(kd)));
                    q(k) = q(k) * (1 - pi_hat(d+Delta+1) * chi(x(kd)));
                end
            end
        end

        p = q - thetaFP_hat*z;

        logL(n) = logL(n) + sum( ...
            chi(y(:,n)) .* log(1-p) + ...
            (1-chi(y(:,n))) .* log(p));

        % Store estimated parameters
        model(n).pi      = pi_hat;
        model(n).thetaFP = thetaFP_hat;
        model(n).thetaV  = thetaV_hat;

        % ------------------------------------------------------
        % Information criterion (AIC)
        % ------------------------------------------------------

        criterion_score(1+Delta,n) = ...
            -2*logL(n) + 2*(2*Delta+3);
    end

    models{1+Delta} = model;
end

%% ==============================================================
% SELECT BEST Δ PER SENSOR
% ==============================================================

bestModel = cell(numSensors,1);
bestDelta = zeros(numSensors,1);

for n = 1:numSensors

    [~,bestDelta_] = min(criterion_score(:,n));

    bestModel{n} = models{bestDelta_}(n);
    bestDelta(n) = bestDelta_ - 1;
end


%% ==============================================================
% POSTERIOR ERROR ESTIMATION
% Compute Pr(sensor decision is wrong | data)
% ==============================================================

% err(k,n) = posterior probability that sensor n
% makes an incorrect decision at time k.

err = zeros(T, numSensors);

for n = 1:numSensors

    % Retrieve best model parameters for sensor n
    pi_hat       = bestModel{n}.pi;        % delay kernel
    thetaFP_hat  = bestModel{n}.thetaFP;   % false positive rate
    thetaV_hat   = bestModel{n}.thetaV;    % oracle activity rate
    Delta_n      = bestDelta(n);

    % Pre-compute q(k) = Pr(no true event influences time k)
    q = ones(T,1);

    for k = 1:T

        % Compute probability that no aligned oracle event
        % contributes to sensor detection at time k
        for d = -Delta_n:Delta_n

            kd = k + d;

            if kd >= 1 && kd <= T
                q(k) = q(k) * ...
                    (1 - pi_hat(d + Delta_n + 1) * chi(x(kd)));
            end
        end

        % ------------------------------------------------------
        % Posterior error computation via Bayes rule
        %
        % Two cases:
        %   1) Sensor reports detection
        %   2) Sensor reports no detection
        % ------------------------------------------------------

        if chi(y(k,n))
            % Case 1: sensor reports detection

            num_e = (1 - thetaV_hat) * thetaFP_hat;
            den_e = num_e + (1 - q(k)) * thetaV_hat;

        else
            % Case 2: sensor reports no detection

            num_e = q(k) * thetaV_hat;
            den_e = num_e + ...
                    (1 - thetaFP_hat) * (1 - thetaV_hat);
        end

        % Posterior probability of wrong detection
        err(k,n) = num_e / den_e;
    end
end



%% ==============================================================
% SENSOR ERROR SUMMARY
% ==============================================================

% Average posterior error per sensor (percentage)

avgErr = zeros(1, numSensors);

parfor n = 1:numSensors
    avgErr(n) = 100 * mean(err(:,n));
end

fprintf('\n');
disp('Average sensor errors [%]:');
disp(avgErr);

% Convert back to [0,1] scale for later use
avgErr = avgErr / 100;

% --------------------------------------------------------------
% Optional debugging:
% Uncomment to inspect signals and errors
% --------------------------------------------------------------
% [x y err]
% error('stop')



%% ==============================================================
% GREEDY NEAREST-NEIGHBOR SENSOR MATCHING
%
% Goal:
%   For each oracle vehicle, select the best corresponding
%   sensor detection within a temporal window.
%
% Strategy:
%   - Process oracle vehicles chronologically
%   - Consider only admissible detections within +/- W
%   - Minimize association cost (vehicle-class discrepancy)
%   - Break ties by minimizing temporal distance
%   - Enforce one-to-one matching and temporal consistency
% ==============================================================

% Oracle vehicle time instants
kx = find(x);
numVehs = numel(kx);

% Best solution containers
bestScore = zeros(numSensors,1);
bestW     = bestDelta(:);
bestTimes = NaN(numVehs,numSensors);

% Association cost parameters
numCat = 4;
EXPONENT = 1;
nrm_cat = 1 + numCat^EXPONENT;
Prob_factor = 100;
Penalty = 1 + ceil(Prob_factor*T);

% Maximum acceptable posterior error
E = 0.5*ones(1,numSensors);

associations_compatible   = zeros(1,numSensors);
associations_incompatible = zeros(1,numSensors);
associations_unmatched    = zeros(1,numSensors);

for n = 1:numSensors

    W = bestW(n);
    timesArray = NaN(numVehs,1);

    % Last assigned detection: enforce one-to-one matching
    % and temporal consistency
    lastMatchedTime = 0;

    for v = 1:numVehs

        % ------------------------------------------------------
        % 1) Generate admissible candidates
        % ------------------------------------------------------

        % Temporal window around the oracle vehicle
        idx = (max(1,kx(v)-W):min(T,kx(v)+W))';

        % Explicitly construct column vectors to avoid
        % implicit expansion in the logical condition
        sensorDetections = y(idx,n);
        posteriorErrors  = err(idx,n);
        exactTime        = (idx == kx(v));

        % Retain:
        %   - actual sensor detections;
        %   - detections with acceptable posterior error;
        %   - exact-time detections, regardless of posterior error.
        valid = (sensorDetections > 0) & ...
                ((posteriorErrors <= E(n)) | exactTime);

        idx = idx(valid);

        % Enforce chronological matching
        idx = idx(idx > lastMatchedTime);

        if isempty(idx)
            associations_unmatched(n) = ...
                associations_unmatched(n) + 1;
            continue
        end

        % ------------------------------------------------------
        % 2) Compute local association costs
        % ------------------------------------------------------

        candidateCosts = Penalty*ones(numel(idx),1);

        for j = 1:numel(idx)

            k = idx(j);

            if k == kx(v) && y(k,n) == x(kx(v))

                % Exact time and class match
                candidateCosts(j) = 0;

            else

                % Imperfect association: penalize class mismatch
                classDiff = abs(y(k,n)-x(kx(v)));

                candidateCosts(j) = ceil( ...
                    Prob_factor * ...
                    (1 + classDiff^EXPONENT)/nrm_cat );

            end
        end

        % ------------------------------------------------------
        % 3) Nearest-neighbor selection
        % ------------------------------------------------------

        % First criterion: minimum association cost
        minCost = min(candidateCosts);

        jdx = find(candidateCosts == minCost);

        % Second criterion: minimum temporal distance
        distances = abs(idx(jdx)-kx(v));
        jmin = find(distances == min(distances));
        
        j = jdx(max(jmin));

        % ------------------------------------------------------
        % 4) Accept or reject the selected association
        % ------------------------------------------------------

        if candidateCosts(j) < Penalty

            k_hat = idx(j);
            timesArray(v) = k_hat;

            % Update the last assigned detection
            lastMatchedTime = k_hat;

            if candidateCosts(j) == 0
                associations_compatible(n) = ...
                    associations_compatible(n) + 1;
            else
                associations_incompatible(n) = ...
                    associations_incompatible(n) + 1;
            end

        else

            associations_unmatched(n) = ...
                associations_unmatched(n) + 1;

        end

    end

    % ----------------------------------------------------------
    % 5) Store the resulting associations
    % ----------------------------------------------------------

    bestScore(n) = sum(~isnan(timesArray));
    bestTimes(:,n) = timesArray;

end

%%
associations_compatible
associations_incompatible
associations_unmatched


%error('STOP here')

%% ============================================================
% OUTPUT RESULTS
%% ============================================================

fprintf('\n=== SENSOR MATCHING OUTPUT ===\n');
fprintf('Videocamera\n')
fprintf('Number of real detections = %d\n', numVehs);
fprintf('Time instant: t = t_x0 + k,\n')
fprintf('              where t_x0 = %d,\n', tm)
fprintf('              and 1 <= k <= %d\n', T)

% Count occurrences per sensor
associations = sum(~isnan(bestTimes),1);
for n = 1:numSensors
    fprintf('\nSensor %2d\n', n);
    fprintf('Selected Delta = %d\n', bestDelta(n));
    fprintf('Optimal temporal window W = %d\n', bestW(n));
    fprintf('Number of associations = %d\n', associations(n));
    fprintf(['Time instant: t = t_y0' num2str(n) ' + k_hat,\n'])
    fprintf(['              where t_y0' num2str(n) ' = %d\n'], tm+mu(n))
end



% Detailed per-vehicle sensor assignments
fail_counter = 0;
Confusion_Matrix = zeros(numCat,numCat+1,numSensors);
fprintf('\n\nSensor matches per oracle vehicle:\n');
for v = 1:numVehs
    if sum(isnan(bestTimes(v,:))) == numSensors
        fail_counter = fail_counter + 1;
        fprintf('Vehicle %d (oracle k = %d): x = %d ------- \n',...
            v, kx(v), x(kx(v)));
    else
        fprintf('Vehicle %d (oracle k = %d): x = %d\n',...
            v, kx(v), x(kx(v)));
    end
    xx = x(kx(v));
    for n = 1:numSensors
        if ~isnan(bestTimes(v,n))
            fprintf('  Sensor %2d : k_hat = %d, y = %d\n',...
                n, bestTimes(v,n), y(bestTimes(v,n),n));
            yy = y(bestTimes(v,n),n);
            Confusion_Matrix(xx,yy,n) = Confusion_Matrix(xx,yy,n) + 1;
        else
            fprintf('  Sensor %2d : no detection\n', n);
            yy = numCat + 1;
            Confusion_Matrix(xx,yy,n) = Confusion_Matrix(xx,yy,n) + 1;
        end
    end
end

%% Confusion Matrix: computation of Accuracy, Precision, Recall and Matthews correlation coefficient

Confusion_Matrix

No_detection = Confusion_Matrix(:,numCat+1,:);

Confusion_Matrix = Confusion_Matrix(:,1:numCat,:);

% Get dimensions of the hypermatrix
[num_rows, num_cols, num_slices] = size(Confusion_Matrix);

% Preallocate arrays to store global metrics for each slice (n = 1, 2, 3)
Accuracy_Global_All = zeros(num_slices, 1);
MCC_All = zeros(num_slices, 1);

% Loop through the third dimension (slices n = 1, 2, 3)
for n = 1:num_slices
    
    % Extract the current 2D confusion matrix slice
    Current_Matrix = Confusion_Matrix(:, :, n);
    
    % --- 1. GLOBAL ACCURACY CALCULATION ---
    TP_global = sum(diag(Current_Matrix)); 
    Total_Data = sum(Current_Matrix(:)) + sum(No_detection(:,:,n));  
    
    if Total_Data > 0
        Accuracy_Global_All(n) = TP_global / Total_Data;
    else
        Accuracy_Global_All(n) = 0;
    end

    % --- 2. PRECISION AND RECALL PER CLASS ---
    Precision_per_class = zeros(num_rows, 1);
    Recall_per_class = zeros(num_rows, 1);

    for i = 1:num_rows
        TP = Current_Matrix(i, i);
        Total_Row_Real = sum(Current_Matrix(i, :)) + sum(No_detection(i,:,n));
        Total_Col_Pred = sum(Current_Matrix(:, i));
        
        % Calculate Recall (handle division by zero)
        if Total_Row_Real > 0
            Recall_per_class(i) = TP / Total_Row_Real;
        else
            Recall_per_class(i) = 0;
        end
        
        % Calculate Precision (handle division by zero)
        if Total_Col_Pred > 0
            Precision_per_class(i) = TP / Total_Col_Pred;
        else
            Precision_per_class(i) = 0;
        end
    end

    % --- 3. MULTI-CLASS MATTHEWS CORRELATION COEFFICIENT (MCC) ---
    % Gorodkin generalization for rectangular or non-square matrices
    c = sum(diag(Current_Matrix));
    s = sum(Current_Matrix(:)) + sum(No_detection(:,:,n));
    
    % Column sums for the C vehicle classes
    pk = sum(Current_Matrix, 1);
    
    % Row sums, including unmatched detections
    qk = sum(Current_Matrix, 2)' + No_detection(:,1,n)';
    
    % Marginal corresponding to the unmatched-detection column
    p0 = sum(No_detection(:,:,n));
    
    num = c*s - sum(pk .* qk);
    
    den = sqrt((s^2 - sum(pk.^2) - p0^2) * ...
               (s^2 - sum(qk.^2)));

    if den == 0
        MCC_All(n) = 0;
    else
        MCC_All(n) = 100 * num / den;
    end

    % --- 4. DISPLAY RESULTS FOR THE CURRENT SLICE ---
    fprintf('==================================================\n');
    fprintf('       EVALUATION RESULTS FOR SLICE n = %d       \n', n);
    fprintf('==================================================\n');
    fprintf('Global Accuracy : %.2f%%\n', Accuracy_Global_All(n) * 100);
    fprintf('MCC             : %.2f%%\n\n', MCC_All(n));

    fprintf('Per-Class Breakdown:\n');
    for i = 1:num_rows
        fprintf('  Class %d -> Precision: %6.2f%% | Recall: %6.2f%%\n', ...
                i, Precision_per_class(i) * 100, Recall_per_class(i) * 100);
    end
    fprintf('==================================================\n\n');
end







%% ============================================================
% FIND REDUNDANT SENSOR SUBSETS
% Identify subsets of sensors that can be removed without
% decreasing the total number of vehicles detected
%% ============================================================

% Store subsets of removable sensors
removableSubsets = {};

% Total vehicles detected with all sensors
fullDetection = sum(~all(isnan(bestTimes),2));

% Loop over all possible subsets of sensors (power set)
for n = 1:numSensors  % subset size
    subsets = nchoosek(1:numSensors,n);
    for s = 1:size(subsets,1)
        removeSensors = subsets(s,:);  % candidate subset to remove
        
        % Temporary matrix with these sensors removed
        tempTimes = bestTimes;
        tempTimes(:,removeSensors) = NaN;
        
        % Count vehicles still detected
        carsDetected = sum(~all(isnan(tempTimes),2));
        
        % If unchanged, mark as removable
        if carsDetected == fullDetection
            removableSubsets{end+1} = removeSensors; 
        end
    end
end

%% ================================
% Display results
%% ================================

fprintf('\nRedundant sensor subsets (removable without total loss of association):\n');
if isempty(removableSubsets)
    fprintf('  None\n');
    fprintf('Total failures: %d\n', fail_counter);
else
    for s = 1:numel(removableSubsets)
        subset = removableSubsets{s};
        if isempty(subset)
            fprintf('  Empty subset (remove no sensors)\n');
        else
            fprintf('  Sensors: %s\n', mat2str(subset));
        end
    end
end



%% ============================================================
% CLASS MISMATCH ANALYSIS
%
% A mismatch is counted ONLY if:
%   - The sensor has an effective detection (bestTimes not NaN)
%   - The detected vehicle class differs from the oracle class
%
% For each sensor:
%   mismatchCount(n) ranges from 0 up to sensorCounts(n)
%% ============================================================

mismatchCount = zeros(1,numSensors);

for n = 1:numSensors
    
    count = 0;
    
    for v = 1:numVehs
        
        k_hat = bestTimes(v,n);
        
        % Consider only effective detections
        if ~isnan(k_hat)
            
            trueClass  = x(kx(v));       % oracle vehicle class
            sensorClass = y(k_hat,n);    % detected vehicle class
            
            % Count mismatch if classes differ
            if sensorClass ~= trueClass
                count = count + 1;
            end
        end
    end
    
    mismatchCount(n) = count;
end

% Display mismatch statistics
fprintf('\nVehicle class mismatches per sensor:\n');
for n = 1:numSensors
    fprintf('Sensor %2d: %d mismatches over %d associations\n', ...
        n, mismatchCount(n), associations(n));
end



%% ==============================================================
% CLOSE COMMAND WINDOW LOGGING
% ==============================================================

diary off;

fprintf('\nCommand Window output saved to: %s\n', logFile);


















%*****************************************************************






















function [mu_hat, mu_all, J, Hhat, penalty] = ...
    estimate_lag_hh(Video, tm_x, tM_x, Sensor, tm_y, tM_y)
% ESTIMATE_LAG_HAMMING_HOEFFDING
%
% Estimates the minimum lag mu between two non-periodic binary time series
% using normalized Hamming distance with Hoeffding-based penalization.
%
% Penalization term:
%   lambda * sqrt(|L(mu)|)
%
% INPUT:
%   x, y   binary vectors (0/1) of equal length T
%
% OUTPUT:
%   mu_hat    estimated lag (minimum absolute value among minimizers)
%   mu_all    vector of all tested lags
%   J         penalized cost function values
%   Hhat      normalized Hamming distance
%   penalty   Hoeffding penalization term


    tm = max(tm_x,tm_y);
    tM = min(tM_x,tM_y);
    T = tM-tm+1;
    x = Video(tm:tM);
    y = Sensor(tm:tM);

    % confidence level (must be a value in (0,1))
    confidence = 0.95;

    % ------------------------
    % Define lag range
    % ------------------------
    mu_all = -(T-1):(T-1);
    L_mu_max = length(mu_all);

    Hhat = nan(L_mu_max, 1);
    penalty = nan(L_mu_max, 1);
    J = nan(L_mu_max, 1);

    % ------------------------
    % Loop over all lags
    % ------------------------
    for k = 1:L_mu_max
        mu = mu_all(k);

        if mu >= 0
            ix = 1:(T - mu);
            iy = (1 + mu):T;
        else
            ix = (1 - mu):T;
            iy = 1:(T + mu);
        end

        L_mu = length(ix);   % number of overlapping samples

        % Normalized Hamming distance
        Hhat(k) = mean(xor(x(ix), y(iy)));

        % lambda parameter (which is actually a function of |L(mu)|)
        lambda = sqrt(log(2/(1-confidence+2*confidence*exp(-2*L_mu)))/2);

        % Hoeffding-based uncertainty penalty
        penalty(k) = lambda / sqrt(L_mu);

        % Total cost
        J(k) = Hhat(k) + penalty(k);
    end

    % ------------------------
    % Select optimal lag
    % ------------------------
    Jmin = min(J);
    mu_candidates = mu_all(J == Jmin);

    % Choose the lag with minimum absolute value
    [~, idx] = min(abs(mu_candidates));
    mu_hat = mu_candidates(idx);
end


function value = chi(arg)
    value = ones(size(arg));
    for i = 1:length(arg)
        if arg(i) == 0
            value(i) = 0;
        end
    end
end


