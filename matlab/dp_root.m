function r = dp_root()
%DP_ROOT Repository root (the folder above matlab/).
r = fileparts(fileparts(mfilename('fullpath')));
end
