%% Generate a Hearing-Aid-Realistic Binaural Signal

% Signal generation:
%   1. Generate the room.
%   2. Place the subject at the specified position and orientation.
%   3. Apply VDP to the speech signal
%   4. Apply distance/reflection attenuation to the emitted signal
%   5. Calculate DoV(s)
%   6. Pick up the signal with HRTFs
%   7. (Extract 1-second binaural signal)

clear; clc; close all;

% TODO: make sure that 0 degrees is positive x

%% 1. Room configuration (based on aau listening room)

room.width = 4.14;
room.length = 7.80;
room.height = 2.78;
room.absorption = 0.046; % uniform absorption coefficient
room.maxReflectionOrder = 2; % 0: only direct sound. above 3 seems meaningless
room.wallMargin = 0.25;
room.soundSpeed = 343; % m/s
fs = 48000;


%% 2. Place subjects in room

% what we need to pass in to this script
%{
listener.position = [2, 3];
listener.orientation = 90;  % degrees
listener.hrtf = ...;        % Selected listener HRTF

talker.position = [4, 6];
talker.orientation = 180;   % degrees
talker.vdp = ...;           % Selected talker VDP
%}

roomMiddle = [room.width/2, room.length/2];
listener.position = [roomMiddle(1), roomMiddle(2) - 0.5];
talker.position = [roomMiddle(1), roomMiddle(2) + 0.5];

listener.orientation = 90;
talker.orientation = -90;

function placeSubjectsInRoom(listener, talker, room)
    % place the subject in the room with a specified distance
end

%% 3. Generate binaural signal in room

% function binauralSignal = generate_room_signal( ...
%     room, listener, talker, speechSignal, cfg) % cfg is for fs
% 
%     % 1. Calculate direct and reflected propagation paths
% 
%     % 2. For each path:
%     %    a. Calculate outgoing talker direction
%     %    b. Apply VDP
%     %    c. Apply distance attenuation
%     %    d. Apply reflection attenuation
%     %    e. Apply propagation delay
%     %    f. Calculate incoming listener direction
%     %    g. Apply left and right HRTFs
%     %    h. Add contribution to binaural output
% 
%     % 3. Extract one-second observation window
% 
% end


function paths = calculate_room_paths(room, listener, talker)
    c = room.soundSpeed;

    W = room.width;
    L = room.length;
    maxOrder = room.maxReflectionOrder;

    source = talker.position;
    receiver = listener.position;

    % Check that both positions are inside the room
    assert(source(1) >= 0 && source(1) <= W && ...
           source(2) >= 0 && source(2) <= L, ...
           'Talker position must be inside the room.');

    assert(receiver(1) >= 0 && receiver(1) <= W && ...
           receiver(2) >= 0 && receiver(2) <= L, ...
           'Listener position must be inside the room.');

    % Generate image sources
    paths = struct( ...
        'imagePosition', {}, ...
        'reflectionOrder', {}, ...
        'distance', {}, ...
        'delay', {}, ...
        'outgoingAngle', {}, ...
        'incomingAngle', {});

    pathIdx = 0;

    for m = -maxOrder:maxOrder
        for n = -maxOrder:maxOrder

            % Total number of reflections
            reflectionOrder = abs(m) + abs(n);

            if reflectionOrder > maxOrder
                continue;
            end

            % Image source coordinates
            if mod(m, 2) == 0
                imageX = m * W + source(1);
            else
                imageX = (m + 1) * W - source(1);
            end
            
            if mod(n, 2) == 0
                imageY = n * L + source(2);
            else
                imageY = (n + 1) * L - source(2);
            end
            
            imagePosition = [imageX, imageY];

            % Vector from image source to listener
            dx = receiver(1) - imageX;
            dy = receiver(2) - imageY;

            % Propagation distance
            distance = hypot(dx, dy);

            % Propagation delay
            delay = distance / c;

            % Actual outgoing direction at the talker.
            % Account for unfolding/reflection parity.
            outgoingX = (-1)^m * dx;
            outgoingY = (-1)^n * dy;

            outgoingAngle = atan2d(outgoingY, outgoingX);

            % Apparent incoming direction at the listener.
            % Direction pointing from listener towards image source.
            incomingAngle = atan2d(-dy, -dx);

            % Store path
            pathIdx = pathIdx + 1;

            paths(pathIdx).imagePosition = imagePosition;
            paths(pathIdx).reflectionOrder = reflectionOrder;
            paths(pathIdx).distance = distance;
            paths(pathIdx).delay = delay;
            paths(pathIdx).outgoingAngle = outgoingAngle;
            paths(pathIdx).incomingAngle = incomingAngle;

        end
    end

    % Sort paths by reflection order and distance
    [~, sortIdx] = sortrows( ...
        [[paths.reflectionOrder]', [paths.distance]'], [1 2]);

    paths = paths(sortIdx);
end

paths = calculate_room_paths(room, listener, talker);

function paths = calculate_path_propagation(paths, room)
    % Constants
    c = room.soundSpeed;
    alpha = room.absorption;

    % Validate absorption coefficient
    assert(alpha >= 0 && alpha <= 1, ...
        'Absorption coefficient must be between 0 and 1.');

    assert(~isempty(paths), ...
        'No propagation paths supplied.');

    % Find direct path
    directIdx = find([paths.reflectionOrder] == 0, 1);

    assert(~isempty(directIdx), ...
        'No direct path found.');

    directDistance = paths(directIdx).distance;

    assert(directDistance > 0, ...
        'Direct path distance must be greater than zero.');

    % Pressure reflection coefficient
    R = sqrt(1 - alpha);

    % Calculate propagation properties
    for i = 1:numel(paths)

        distance = paths(i).distance;
        order = paths(i).reflectionOrder;

        % Relative amplitude attenuation
        distanceAttenuation = directDistance / distance;
        reflectionAttenuation = R^order;

        propagationGain = ...
            distanceAttenuation * reflectionAttenuation;

        % Propagation delay
        delaySeconds = distance / c;

        delaySamples = delaySeconds * 48000;

        % Separate integer and fractional delay
        integerDelay = floor(delaySamples);
        fractionalDelay = delaySamples - integerDelay;

        % Store results
        paths(i).propagationGain = propagationGain;
        paths(i).delaySamples = delaySamples;
        paths(i).integerDelay = integerDelay;
        paths(i).fractionalDelay = fractionalDelay;
    end
end

paths = calculate_path_propagation(paths, room);

function outputSignal = apply_room_propagation(inputSignal, paths)
    inputSignal = inputSignal(:);

    assert(~isempty(inputSignal), ...
        'Input signal cannot be empty.');

    assert(~isempty(paths), ...
        'No propagation paths supplied.');

    % Find the maximum propagation delay
    maxDelay = max([paths.delaySamples]);

    % Allocate output buffer
    outputLength = length(inputSignal) + ceil(maxDelay) + 1;

    outputSignal = zeros(outputLength, 1);

    % Process each propagation path
    for i = 1:numel(paths)

        gain = paths(i).propagationGain;
        delay = paths(i).delaySamples;

        % Split delay into integer and fractional parts
        integerDelay = floor(delay);
        fractionalDelay = delay - integerDelay;

        % Apply fractional delay using linear interpolation
        delayedSignal = zeros(length(inputSignal) + 1, 1);

        delayedSignal(1:end-1) = ...
            delayedSignal(1:end-1) + ...
            (1 - fractionalDelay) * inputSignal;

        delayedSignal(2:end) = ...
            delayedSignal(2:end) + ...
            fractionalDelay * inputSignal;

        % Apply propagation gain
        delayedSignal = gain * delayedSignal;

        % Insert delayed signal into output
        startIdx = integerDelay + 1;
        endIdx = startIdx + length(delayedSignal) - 1;

        outputSignal(startIdx:endIdx) = ...
            outputSignal(startIdx:endIdx) + delayedSignal;
    end
end

function paths = assign_directional_measurements( ...
    paths, talker, listener, vdpAngles, hrtfAngles)

    % Convert measurement angles to column vectors
    vdpAngles = vdpAngles(:);
    hrtfAngles = hrtfAngles(:);

    assert(~isempty(vdpAngles), 'No VDP angles provided.');
    assert(~isempty(hrtfAngles), 'No HRTF angles provided.');

    for i = 1:numel(paths)

        % VDP: outgoing direction relative to talker

        vdpRelativeAngle = mod( ...
            paths(i).outgoingAngle - talker.orientation, 360);

        % Circular angular difference, handling 0/360 degrees
        vdpDifferences = abs(mod( ...
            vdpAngles - vdpRelativeAngle + 180, 360) - 180);

        [vdpError, vdpIndex] = min(vdpDifferences);

        % HRTF: incoming direction relative to listener

        hrtfRelativeAngle = mod( ...
            paths(i).incomingAngle - listener.orientation, 360);

        hrtfDifferences = abs(mod( ...
            hrtfAngles - hrtfRelativeAngle + 180, 360) - 180);

        [hrtfError, hrtfIndex] = min(hrtfDifferences);

        % Store results

        paths(i).vdpRelativeAngle = vdpRelativeAngle;
        paths(i).vdpIndex = vdpIndex;
        paths(i).vdpMeasurementAngle = vdpAngles(vdpIndex);
        paths(i).vdpAngularError = vdpError;

        paths(i).hrtfRelativeAngle = hrtfRelativeAngle;
        paths(i).hrtfIndex = hrtfIndex;
        paths(i).hrtfMeasurementAngle = hrtfAngles(hrtfIndex);
        paths(i).hrtfAngularError = hrtfError;

    end
end



%% unused function
function calculate_image_sources()
    % Generate virtual sources
end

function calculate_path_geoemetry()
    % Calculate path lengths and directions
end

function apply_vdp()
    % Applie talker directivity
end

function apply_hrtf()
    % Applie listener HRTFs
end

function add_delayed_path()
    % Applie attenuation and add the path to the output
end


%% TESTING

testPathInformation(listener, talker, room)

function testPathInformation(listener, talker, room)
    % Calculate paths
    paths = calculate_room_paths(room, listener, talker);
    
    % Display results
    fprintf('Number of paths: %d\n\n', numel(paths));
    
    for i = 1:numel(paths)
    
        fprintf('Path %d:\n', i);
        fprintf('  Image position: [%.2f, %.2f]\n', ...
            paths(i).imagePosition);
    
        fprintf('  Reflection order: %d\n', ...
            paths(i).reflectionOrder);
    
        fprintf('  Distance: %.3f m\n', ...
            paths(i).distance);
    
        fprintf('  Delay: %.6f s\n', ...
            paths(i).delay);
    
        fprintf('  Outgoing angle: %.2f degrees\n', ...
            paths(i).outgoingAngle);
    
        fprintf('  Incoming angle: %.2f degrees\n\n', ...
            paths(i).incomingAngle);
    
    end

    % plot_room_paths(room, listener, talker, paths)

    paths = calculate_path_propagation(paths, room);
    
    % testDelayAndAmplitude(paths)

    % Example measurement angles
    vdpAngles = 0:30:330;
    hrtfAngles = 0:30:330;
    
    paths = assign_directional_measurements( ...
        paths, talker, listener, vdpAngles, hrtfAngles);

    testDirectionalLookup(paths)
end

function plot_room_paths(room, listener, talker, paths)
    W = room.width;
    L = room.length;

    figure;
    hold on;
    axis equal;
    grid on;

    % Room boundaries
    rectangle('Position', [0, 0, W, L], ...
        'EdgeColor', 'k', 'LineWidth', 2);

    % Talker
    plot(talker.position(1), talker.position(2), ...
        'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 9);

    % Listener
    plot(listener.position(1), listener.position(2), ...
        'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 9);

    % Talker orientation
    quiver(talker.position(1), talker.position(2), ...
        cosd(talker.orientation), sind(talker.orientation), ...
        0.6, 'r', 'LineWidth', 2, 'MaxHeadSize', 2);

    % Listener orientation
    quiver(listener.position(1), listener.position(2), ...
        cosd(listener.orientation), sind(listener.orientation), ...
        0.6, 'b', 'LineWidth', 2, 'MaxHeadSize', 2);

    % Plot image sources and paths
    for i = 1:numel(paths)

        img = paths(i).imagePosition;

        % Direct path
        if paths(i).reflectionOrder == 0
            plot([img(1), listener.position(1)], ...
                 [img(2), listener.position(2)], ...
                 'g-', 'LineWidth', 2);

            plot(img(1), img(2), 'go', ...
                'MarkerFaceColor', 'g');

        else
            % Reflected paths
            plot([img(1), listener.position(1)], ...
                 [img(2), listener.position(2)], ...
                 '--', 'Color', [0.5 0.5 0.5]);

            plot(img(1), img(2), 'kx', ...
                'MarkerSize', 7, 'LineWidth', 1.5);
        end

        % Label image source
        text(img(1) + 0.1, img(2) + 0.1, ...
            sprintf('N=%d', paths(i).reflectionOrder), ...
            'FontSize', 8);

    end

    % Labels
    text(talker.position(1) + 0.1, ...
         talker.position(2) + 0.1, 'Talker', ...
         'Color', 'r', 'FontWeight', 'bold');

    text(listener.position(1) + 0.1, ...
         listener.position(2) + 0.1, 'Listener', ...
         'Color', 'b', 'FontWeight', 'bold');

    % Plot settings
    xlabel('X position [m]');
    ylabel('Y position [m]');
    title('2D Room - Image Source Propagation Paths');

    xlim([-W, 2*W]);
    ylim([-L, 2*L]);

    legend('Room', 'Talker', 'Listener', ...
        'Talker orientation', 'Listener orientation', ...
        'Direct path', 'Direct image source', ...
        'Reflected paths', 'Image sources', ...
        'Location', 'bestoutside');

    hold off;
end

function testDelayAndAmplitude(paths)
    % Generate sine-wave burst
    fs = 48000;
    duration = 0.02;  % 20 ms
    frequency = 1000; % 1 kHz
    
    t = (0:round(duration*fs)-1)' / fs;
    
    inputSignal = sin(2*pi*frequency*t);
    
    % Apply a short fade-in and fade-out
    fadeLength = round(0.002 * fs);
    fade = hann(2*fadeLength);
    
    inputSignal(1:fadeLength) = ...
        inputSignal(1:fadeLength) .* fade(1:fadeLength);
    
    inputSignal(end-fadeLength+1:end) = ...
        inputSignal(end-fadeLength+1:end) .* fade(fadeLength+1:end);
    outputSignal = apply_room_propagation(inputSignal, paths);
    
    % Display path information
    fprintf('\nPropagation results:\n\n');
    
    for i = 1:numel(paths)
    
        fprintf('Path %d:\n', i);
    
        fprintf('  Reflection order: %d\n', ...
            paths(i).reflectionOrder);
    
        fprintf('  Distance: %.3f m\n', ...
            paths(i).distance);
    
        fprintf('  Delay: %.6f s\n', ...
            paths(i).delay);
    
        fprintf('  Delay samples: %.3f\n', ...
            paths(i).delaySamples);
    
        fprintf('  Gain: %.4f\n\n', ...
            paths(i).propagationGain);
    
    end
    
    % Plot input and output signals
    timeInput = (0:length(inputSignal)-1) / fs;
    timeOutput = (0:length(outputSignal)-1) / fs;
    
    figure;
    
    subplot(2,1,1);
    stem(timeInput, inputSignal, 'filled');
    xlabel('Time [s]');
    ylabel('Amplitude');
    title('Input Impulse');
    grid on;
    
    subplot(2,1,2);
    stem(timeOutput, outputSignal, 'filled');
    xlabel('Time [s]');
    ylabel('Amplitude');
    title('Output Signal - Direct Sound and Reflections');
    grid on;
    
    % Plot expected arrival times
    figure;
    hold on;
    grid on;
    
    for i = 1:numel(paths)
    
        arrivalTime = paths(i).delay;
    
        stem(arrivalTime, paths(i).propagationGain, ...
            'filled', 'LineWidth', 1.5);
    
        text(arrivalTime, paths(i).propagationGain, ...
            sprintf('  Order %d', paths(i).reflectionOrder));
    
    end
    
    xlabel('Arrival time [s]');
    ylabel('Propagation gain');
    title('Expected Propagation Arrivals');
    
    hold off;
end

function testDirectionalLookup(paths)
    fprintf('\nDirectional measurement selection:\n');

    for i = 1:numel(paths)
        fprintf(['Path %2d | VDP: %.1f -> %.1f (index %d) | ' ...
                 'HRTF: %.1f -> %.1f (index %d)\n'], ...
            i, ...
            paths(i).vdpRelativeAngle, ...
            paths(i).vdpMeasurementAngle, ...
            paths(i).vdpIndex, ...
            paths(i).hrtfRelativeAngle, ...
            paths(i).hrtfMeasurementAngle, ...
            paths(i).hrtfIndex);
    end
end