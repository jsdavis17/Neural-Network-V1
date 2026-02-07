function digit_gui
    % Load trained network safely
    S = load("trained_network.mat", "network");
    network = S.network;

    % Create figure and axes
    fig = uifigure("Name", "Digit Recognizer", "Position", [100 100 450 500]);
    ax = uiaxes(fig, "Position", [50 120 300 300]);
    ax.XTick = [];
    ax.YTick = [];
    ax.Box = "on";
    axis(ax, [0 1 0 1]);
    hold(ax, "on");

    % Store drawn points
    drawn_points = [];

    % Live prediction label
    liveLabel = uilabel(fig, "Text", "Draw a digit", ...
        "Position", [50 430 300 30], "FontSize", 16, "HorizontalAlignment", "center");

    % Button to clear drawing
    uibutton(fig, "Text", "Clear", ...
        "Position", [50 50 100 30], ...
        "ButtonPushedFcn", @(btn, event) clearDrawing());

    % Toggle button for debug preview
    debugToggle = uibutton(fig, "state", ...
        "Text", "Debug Preview", ...
        "Position", [250 50 100 30]);

    % Enable freehand drawing
    fig.WindowButtonDownFcn = @startDraw;
    fig.WindowButtonUpFcn = @stopDraw;

    % Drawing state
    drawing = false;

    function startDraw(~, ~)
        drawing = true;
        cp = ax.CurrentPoint;
        drawn_points(end+1,:) = cp(1,1:2);
        fig.WindowButtonMotionFcn = @continueDraw;
    end

    function continueDraw(~, ~)
        if drawing
            cp = ax.CurrentPoint;
            last = drawn_points(end,:);
            drawn_points(end+1,:) = cp(1,1:2);
            line(ax, [last(1) cp(1,1)], [last(2) cp(1,2)], "Color", "k", "LineWidth", 5);
            % Live prediction
            predictDigitLive();
        end
    end

    function stopDraw(~, ~)
        drawing = false;
        fig.WindowButtonMotionFcn = [];
    end

    function clearDrawing()
        cla(ax);
        drawn_points = [];
        liveLabel.Text = "Draw a digit";
    end

    function predictDigitLive()
        if isempty(drawn_points)
            liveLabel.Text = "Draw a digit";
            return;
        end

        % Render drawing to image
        F = getframe(ax);
        img = F.cdata;

        % Preprocess using improved MNIST-style function
        input_vec = preprocess_digit(img);

        % Debug preview if toggle on
        if debugToggle.Value
            figure(999); imshow(reshape(input_vec,28,28), []); title("Live Preprocessed Digit"); drawnow;
        end

        % Predict
        output = network.feed_forward(input_vec);
        [~, pred] = max(output);
        liveLabel.Text = sprintf("Prediction: %d", pred-1);
    end
end

%% --- Preprocessing function ---
function input_vec = preprocess_digit(img)
    % Convert to double and invert
    img = double(rgb2gray(img)) / 255;
    img = 1 - img;

    % Gaussian smoothing to connect thin strokes
    img = imgaussfilt(img, 1);

    % Adaptive threshold to preserve thin strokes
    BW = imbinarize(img, 'adaptive', 'Sensitivity', 0.5);

    % Keep largest connected component
    CC = bwconncomp(BW);
    numPixels = cellfun(@numel, CC.PixelIdxList);
    if isempty(numPixels)
        input_vec = zeros(28*28,1);
        return;
    end
    [~, idx] = max(numPixels);
    BW(:) = 0;
    BW(CC.PixelIdxList{idx}) = 1;

    % Crop around the digit with padding
    stats = regionprops(BW, 'BoundingBox');
    bbox = stats.BoundingBox;
    pad = 5; % add 5 pixels padding around bbox
    x1 = max(floor(bbox(1))-pad, 1);
    y1 = max(floor(bbox(2))-pad, 1);
    x2 = min(ceil(bbox(1)+bbox(3))+pad, size(BW,2));
    y2 = min(ceil(bbox(2)+bbox(4))+pad, size(BW,1));
    digit_crop = BW(y1:y2, x1:x2);

    % Resize to 20x20 (MNIST style)
    digit_resized = imresize(double(digit_crop), [20 20], 'bilinear');

    % Normalize stroke intensity
    if max(digit_resized(:)) > 0
        digit_resized = digit_resized / max(digit_resized(:));
    end

    % Pad to 28x28
    padded = padarray(digit_resized, [4 4], 0, 'both');

    % Center mass
    stats_mass = regionprops(padded, 'Centroid');
    if ~isempty(stats_mass)
        c = stats_mass.Centroid;
        shift = round([14 14] - c);
        padded = imtranslate(padded, shift, 'OutputView','same');
    end

    % Flatten to column vector
    input_vec = padded(:);
end

