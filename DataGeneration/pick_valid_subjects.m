function validSubjects = pick_valid_subjects(subjectFiles, notContainArg, containArg)
    % sort by filename
    [~, idx] = sort({subjectFiles.name});
    subjectFiles = subjectFiles(idx);
    
    % filter filenames
    objNames = upper({subjectFiles.name});

    % check exclusion patterns
    excludeMatches = cellfun(...
        @(p) contains(objNames, upper(p)), ...
        notContainArg, 'UniformOutput', false);

    % check inclusion patterns
    includeMatches = cellfun(...
        @(p) contains(objNames, upper(p)), ...
        containArg, 'UniformOutput', false);

    % combine filtering conditions
    validIdx = ...
        ~any(vertcat(excludeMatches{:}), 1) & ...
        all(vertcat(includeMatches{:}), 1);
    
    validSubjects = subjectFiles(validIdx);
end