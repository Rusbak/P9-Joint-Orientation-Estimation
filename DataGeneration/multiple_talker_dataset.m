%% Multiple VDP Binaural Dataset Generator

% Signal generation:
%   1. Load multiple VDP sets. (Measured from phonetically balanced sentence)
%   2. Rotate the receiver pair according to talker orientation.
%   3. Generate clean source signals (chirps).
%   4. Apply free-field propagation delay and spherical spreading.
%   5. Save binaural signals and labels to HDF5.

clear;
clc;
close all;

%% 1. Configuration

cfg.fs = 48000;               % Sampling frequency [Hz]
cfg.signalDuration = 0.25;    % Chirp duration [s]
cfg.soundSpeed = 343;         % Speed of sound in air [m/s]
cfg.numClasses = 60;          % One class per measured azimuth if classification
cfg.labelMode = 'regression'; % 'regression' or 'classification'
cfg.signalDataType = 'single';
cfg.randomSeed = 42;

% Fixed conversational layout
cfg.listenerPosition = [0, 0];
cfg.pairDistance = 2.5;
cfg.talkerPosition = [cfg.pairDistance, 0];

cfg.coordinateSystem = 'cartesian';
cfg.referenceAxisDeg = 0;  % Positive x-axis

% Direction from listener to talker
cfg.listenerBearing = atan2d( ...
    cfg.talkerPosition(2) - cfg.listenerPosition(2), ...
    cfg.talkerPosition(1) - cfg.listenerPosition(1));

% Direction from talker to listener
cfg.talkerBearing = atan2d( ...
    cfg.listenerPosition(2) - cfg.talkerPosition(2), ...
    cfg.listenerPosition(1) - cfg.talkerPosition(1));

cfg.outputFile = 'Datasets/multiple_talker_dataset.h5';

cfg.talkerFolder = ...
    'D:\Python Projects\P9Datasets\VDP_Porschmann_database\Sentence_Upsampled';
cfg.listenerSOFAFile = ...
    'D:\Python Projects\P9Datasets\HRTF_OlHeaD_database\HRIRs_SOFA\VP_N6-ED.SOFA';

% find all filenames
talkerFiles = dir(fullfile(cfg.talkerFolder, '*.SOFA'));

% sort by filename
[~, idx] = sort({talkerFiles.name});
talkerFiles = talkerFiles(idx);

% filter filenames
talkerNames = upper({talkerFiles.name});
validTalkers = ...
    ~contains(talkerNames, 'SPARSE') & ...
    contains(talkerNames, 'UPSAMPLED'); 

% store full paths
cfg.talkerFiles = fullfile(...
    {talkerFiles(validTalkers).folder}, ...
    {talkerFiles(validTalkers).name});

assert(~isempty(cfg.talkerFiles), 'No valid SOFA files found.');


%% 2. Read talker measurements

function checkFileExists(fileName)
    if ~isfile(fileName)
        error('File not found: %s', fileName);
    end
end

function checkTalkerMetaData(receiverPosition)
    % ReceiverPosition is [M x R]
    if size(receiverPosition, 1) ~= 3 || size(receiverPosition, 2) ~= 2702
        error('Expected ReceiverPosition to have size [3 x 2702]; got %s.', ...
            mat2str(size(receiverPosition)));
    end
end

function horizontalIdx = getHorizontalPlaneMeasurements(elevationDeg)
    horizontalIdx = find(abs(elevationDeg) < 1e-6);
    if isempty(horizontalIdx)
        error('No elevation=0 degree measurements found in the SOFA file.');
    end
end

function checkUniqueAndUniformSpacing(anglesDeg)
    if numel(unique(round(anglesDeg, 6))) ~= numel(anglesDeg)
        error('Duplicate horizontal azimuths found in the SOFA measurements.');
    end
    if numel(anglesDeg) ~= 60
        warning('Expected 60 horizontal measurements, found %d.', numel(anglesDeg));
    end
    
    % angular gaps are between [5, 7], due to the Lebedev 2702 pattern. (maybe
    % we remove angles: 0, 90, 180 and 270), since those are 'in-betweeners'
    % circularGaps = diff([anglesDeg, anglesDeg(1) + 360]);
    % if any(abs(circularGaps - 6.0) > 1e-4)
    %     warning('Horizontal azimuths are not all separated by 6.0 degrees.');
    % end
end

numTalkers = numel(cfg.talkerFiles);
talkers = struct([]);

for fileIdx = 1:numTalkers
    talkerFile = cfg.talkerFiles{fileIdx};
    [~, talkerName, ext] = fileparts(talkerFile);

    checkFileExists(talkerFile)

    receiverPositions = ncread(talkerFile, 'ReceiverPosition');

    % Spherical ReceiverPosition:
    % row 1 = azimuth [degrees], row 2 = elevation [degrees], row 3 = radius [m].
    receiverPositions = squeeze(receiverPositions); % i don't think this does anything
    
    checkTalkerMetaData(receiverPositions)
    
    azimuthDeg = mod(double(receiverPositions(1, :)), 360); % [0, 359]
    elevationDeg = double(receiverPositions(2, :)); % [-90, 90]
    radiusM = double(receiverPositions(3, :)); % constant 1 m
    
    % Select only horizontal-plane measurements.
    horizontalIdx = getHorizontalPlaneMeasurements(elevationDeg);
    
    % Sort by azimuth for deterministic ordering.
    [angleDegs, sortOrder] = sort(azimuthDeg(horizontalIdx));
    measurementIdx = horizontalIdx(sortOrder);
    
    % Confirm that the selected directions are unique and uniformly spaced.
    checkUniqueAndUniformSpacing(angleDegs)

    % Store the talkers's information
    talkers(fileIdx).name = talkerName;
    talkers(fileIdx).fromDataset = 'Porschmann';
    talkers(fileIdx).angleDegs = angleDegs;
    talkers(fileIdx).measurementIdx = measurementIdx;
    talkers(fileIdx).sourceDistance = radiusM(1);
end

% listener information
listenerSourcePosition = ncread(cfg.listenerSOFAFile, 'SourcePosition');
listenerHrir = ncread(cfg.listenerSOFAFile, 'Data.IR');
listenerSofaFs = double(ncread(cfg.listenerSOFAFile, 'Data.SamplingRate'));

listenerAzimuthDeg = mod(double(listenerSourcePosition(1, :)), 360);
listenerElevationDeg = double(listenerSourcePosition(2, :));
listenerDistanceM = double(listenerSourcePosition(3, :));

listenerHorizontalIdx = find(abs(listenerElevationDeg) < 1e-6);
[listenerAngleDegs, listenerSortOrder] = sort(azimuthDeg(listenerHorizontalIdx));
listenerMeasurementIdx = listenerHorizontalIdx(listenerSortOrder);

fprintf('Loaded SOFA file: %s\n', cfg.listenerSOFAFile);
fprintf('SOFA sampling rate: %.0f Hz\n', listenerSofaFs);
% fprintf('HRIR size [samples, receivers, measurements]: %s\n', ...
%     mat2str(size(listenerHrir)));
fprintf('Selected horizontal directions: %d\n', numel(listenerAngleDegs));
% fprintf('Azimuths (degrees):\n');
% disp(listenerAnglesDeg);
fprintf('Source distance(s) among selected directions (m):\n');
disp(unique(listenerDistanceM(listenerMeasurementIdx)));

%% 3. Reconstruct full frequency spectrum

function checkFs(talkerFs, expectedFs)
    if abs(talkerFs - expectedFs) > 1e-6
        error('SOFA sampling rate (%g Hz) does not match the expected sampling rate (%g Hz).', ...
            talkerFs, expectedFs);
    end
end

function checkFrequencyBins(dataReal, dataImag)
    % Layout of Data.Real/Imag is [N x R x M].
    if size(dataReal, 1) ~= 513 || size(dataImag, 1) ~= 513
        error('Expected Data.Real/Imag to have 513 frequency bins; got %d and %d.', ...
            size(dataReal, 1), size(dataImag, 1));
    end
end

function checkFrequenciesMatchesBins(numFrequencies, frequencyBins)
    if numFrequencies ~= frequencyBins
        error('Frequency response dimensions do not match frequency vector.');
    end
end

for fileIdx = 1:numTalkers
    talkerFile = cfg.talkerFiles{fileIdx};

    % Calculate the talker sampling rate
    frequencyVector = ncread(talkerFile, 'N');
    frequencyBins = numel(frequencyVector);

    talkerFs = 2 * frequencyVector(end);
    checkFs(talkerFs, cfg.fs)
    talkers(fileIdx).fs = talkerFs;

    dataReal = double(ncread(talkerFile, 'Data.Real'));
    dataImag = double(ncread(talkerFile, 'Data.Imag'));
    checkFrequencyBins(dataReal, dataImag)

    frequencyResponses = complex(dataReal.', dataImag.'); % i like having [R x N] instead

    numReceivers = size(frequencyResponses,1);
    numFrequencies = size(frequencyResponses,2);
    checkFrequenciesMatchesBins(numFrequencies, frequencyBins)

    % assuming positive frequencies include both DC and Nyquist
    nfft = 2 * (numFrequencies - 1);
    
    talkers(fileIdx).impulseResponses = zeros(numReceivers, nfft, ...
        'like', frequencyResponses); % keeps same input type
    
    for m = 1:numel(measurementIdx)
        receiverIdx = measurementIdx(m); % this way we only compute for receivers on the horizontal plane

        % Select one receiver direction
        H = frequencyResponses(receiverIdx,:); % complex frequency response
        
        % Build a Hermitian-symmetric spectrum
        H_full = [H, conj(H(end-1:-1:2))]; % full frequency spectrum
        
        % Convert to time domain
        h = real(ifft(H_full,nfft)); % impulse response
        
        % Store impulse response
        talkers(fileIdx).impulseResponses(receiverIdx,:) = h;
    end
end


%% 4. Generate source signal (chirp)

rng(cfg.randomSeed);

source.numChirps = 20;

source.fs = cfg.fs;
source.numTimeSamples = round(cfg.signalDuration * source.fs);
source.timeSteps = (0:source.numTimeSamples-1)' / source.fs;

source.minFrequency = 300;
source.maxFrequency = 7000;
source.fadeDuration = 0.005;
source.minFreqDiff = 1000;

source.sourceSignals = zeros(source.numTimeSamples, source.numChirps);

% Store chirp parameters for later reference
source.minMaxFreqs = zeros(source.numChirps, 2);

for chirpIdx = 1:source.numChirps
    % Random start and end frequencies.
    f0 = source.minFrequency + ...
        rand * (source.maxFrequency - source.minFrequency);

    f1 = source.minFrequency + ...
        rand * (source.maxFrequency - source.minFrequency);

    % Avoid very small frequency sweeps.
    while abs(f1 - f0) < source.minFreqDiff
        f1 = source.minFrequency + ...
            rand * (source.maxFrequency - source.minFrequency);
    end

    % Generate chirp.
    sourceSignal = chirp( ...
        source.timeSteps, f0, cfg.signalDuration, f1, "linear");

    % Apply fade.
    fadeLength = round(source.fadeDuration * source.fs);
    fadeLength = min(fadeLength, floor(source.numTimeSamples / 2));

    fade = sin(linspace(0, pi/2, fadeLength)').^2;

    sourceSignal(1:fadeLength) = ...
        sourceSignal(1:fadeLength) .* fade;

    sourceSignal(end-fadeLength+1:end) = ...
        sourceSignal(end-fadeLength+1:end) .* flipud(fade);

    % Normalize.
    sourceSignal = sourceSignal / max(abs(sourceSignal));

    % Store signal and parameters.
    source.sourceSignals(:, chirpIdx) = sourceSignal;

    source.minMaxFreqs(chirpIdx,:) = [f0, f1];
end


%% 5. Allocate arrays

porschmann.numAngles = numel(talkers(1).angleDegs);
porschmann.numIrSamples = size(talkers(1).impulseResponses, 2);

numHrirSamples = size(listenerHrir, 1);

numOutputSamples = source.numTimeSamples + porschmann.numIrSamples + numHrirSamples - 2;
numSamples = porschmann.numAngles * numel(talkers) * source.numChirps;

signals = zeros(numOutputSamples, 2, numSamples, cfg.signalDataType);

talkerNames = strings(numSamples, 1);
talkerOrigins = strings(numSamples, 1);
talkerDistances = zeros(numSamples, 1, 'single');

orientationDeg = zeros(numSamples, 1, 'single');
orientationRad = zeros(numSamples, 1, 'single');

classIndex = zeros(numSamples, 1, 'uint16');
classCenterDeg = zeros(numSamples, 1, 'single');

% Additional metadata
chirpLabels = zeros(numSamples, 1, 'uint16');
measurementLabels = zeros(numSamples, 1, 'uint16');


%% 6. Generate binaural samples

% Classification labels are assigned by sorted measured direction.
% This gives 60 classes if cfg.numClasses=60. Regression labels always
% retain the actual measured azimuth in [0, 360).
if cfg.numClasses < 1 || cfg.numClasses ~= round(cfg.numClasses)
    error('cfg.numClasses must be a positive integer.');
end

sampleIdx = 0;

% listener facing talker
listenerAngleIdx = listenerMeasurementIdx(1);
hrirLeft = double(listenerHrir(:, 1, listenerAngleIdx));
hrirRight = double(listenerHrir(:, 2, listenerAngleIdx));

for talkerIdx = 1:numTalkers
    talker = talkers(talkerIdx);
    talkerName = talker.name;
    talkerOrigin = talker.fromDataset;
    talkerFs = talker.fs;
    talkerAngleDegs = talker.angleDegs;
    talkerNumAngles = numel(talkerAngleDegs);
    talkerDistance = talker.sourceDistance;

    for angleIdx = 1:talkerNumAngles
        measurementIdx = talker.measurementIdx(angleIdx);

        ir = double(talker.impulseResponses(measurementIdx,:));

        for chirpIdx = 1:source.numChirps % should be easier to substitute for spoken word dataset later
            sampleIdx = sampleIdx + 1;
            
            sourceSignal = source.sourceSignals(:, chirpIdx);

            % Apply the measured talker VDP.
            emittedSignal = conv(sourceSignal, ir, 'full');
    
            % Receive signal by HRTF
            receivedLeft = conv(emittedSignal, hrirLeft, 'full');
            receivedRight = conv(emittedSignal, hrirRight, 'full');
    
            signals(:, 1, sampleIdx) = ...
                cast(receivedLeft, cfg.signalDataType);
            signals(:, 2, sampleIdx) = ...
                cast(receivedRight, cfg.signalDataType);

            % Regression labels
            orientationDeg(sampleIdx) = single(talkerAngleDegs(angleIdx));
            orientationRad(sampleIdx) = single(deg2rad(talkerAngleDegs(angleIdx)));

            % Classification labels
            bin = floor((angleIdx - 1) * cfg.numClasses / talkerNumAngles);
            bin = min(max(bin, 0), cfg.numClasses - 1);

            classIndex(sampleIdx) = uint16(bin);
            classCenterDeg(sampleIdx) = ...
                single((bin + 0.5) * 360 / cfg.numClasses);

            % Metadata
            talkerNames(sampleIdx) = talkerName;
            talkerOrigins(sampleIdx) = talkerOrigin;
            talkerDistances(sampleIdx) = talkerDistance;
            % we can also do fs and numAngles

            % extra
            chirpLabels(sampleIdx) = uint16(chirpIdx); % we are not storing the specific chirps anyways...
            measurementLabels(sampleIdx) = uint16(measurementIdx);
        end
    end
end


%% 7. Save HDF5 dataset

% make sure the output folder exists
outputFolder = fileparts(cfg.outputFile);
if ~isempty(outputFolder) && ~isfolder(outputFolder)
    mkdir(outputFolder);
end

% keep newest generation
if isfile(cfg.outputFile)
    delete(cfg.outputFile);
end

% Acoustic signals
h5create(cfg.outputFile, '/signals', size(signals), ...
    'Datatype', cfg.signalDataType, ...
    'Deflate', 4, ...
    'ChunkSize', [numOutputSamples, 2, 1]);
h5write(cfg.outputFile, '/signals', signals);

% Labels
h5create(cfg.outputFile, '/orientation_deg', [numSamples, 1], 'Datatype', 'single');
h5write(cfg.outputFile, '/orientation_deg', orientationDeg);

h5create(cfg.outputFile, '/orientation_rad', [numSamples, 1], 'Datatype', 'single');
h5write(cfg.outputFile, '/orientation_rad', orientationRad);

h5create(cfg.outputFile, '/class_index', [numSamples, 1], 'Datatype', 'uint16');
h5write(cfg.outputFile, '/class_index', classIndex);

h5create(cfg.outputFile, '/class_center_deg', [numSamples, 1], 'Datatype', 'single');
h5write(cfg.outputFile, '/class_center_deg', classCenterDeg);


%% 8. Store configuration metadata

% talkers
h5create(cfg.outputFile, '/talker_names', [numSamples, 1], 'Datatype', 'string');
h5write(cfg.outputFile, '/talker_names', talkerNames);

h5create(cfg.outputFile, '/talker_origins', [numSamples, 1], 'Datatype', 'string');
h5write(cfg.outputFile, '/talker_origins', talkerOrigins);

h5create(cfg.outputFile, '/source_distance_m', [numSamples, 1], 'Datatype', 'single');
h5write(cfg.outputFile, '/source_distance_m', talkerDistances);

h5writeatt(cfg.outputFile, '/', 'acoustic_condition', 'free_field_vdps');

% signals
h5writeatt(cfg.outputFile, '/', 'num_samples', numSamples);
h5writeatt(cfg.outputFile, '/', 'source_elevation_deg', 0);
h5writeatt(cfg.outputFile, '/', 'ir_convolution', 'full');
h5writeatt(cfg.outputFile, '/', 'signal_duration_s', cfg.signalDuration);
h5writeatt(cfg.outputFile, '/', 'source_type', 'clean_broadband_chirps');

% extra
h5writeatt(cfg.outputFile, '/', 'sampling_rate_hz', cfg.fs);
h5writeatt(cfg.outputFile, '/', 'num_classes', cfg.numClasses);
h5writeatt(cfg.outputFile, '/', 'label_mode', cfg.labelMode);
h5writeatt(cfg.outputFile, '/', 'orientation_convention', ...
    'Source azimuth relative to fixed talker; SOFA azimuth normalized to [0, 360).');
h5writeatt(cfg.outputFile, '/', 'class_index_convention', ...
    'Zero-based class index assigned in sorted measured-azimuth order.');


%% 9. Report results

fprintf('\nHRTF dataset generation completed.\n');
% fprintf('Output file: %s\n', cfg.outputFile);
% fprintf('Number of examples: %d\n', N);
% fprintf('Sampling frequency: %d Hz\n', fs);
% fprintf('Chirp samples: %d\n', numTimeSamples);
% fprintf('IR samples: %d\n', numIrSamples);
% fprintf('Output samples per channel: %d\n', numOutputSamples);
% fprintf('Label mode: %s\n', cfg.labelMode);
% 
% fprintf('HDF5 contents:\n');
% h5disp(cfg.outputFile);