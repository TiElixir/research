from calibration.__main__ import main
import sys
sys.argv=[sys.argv[0],"validate-data",*sys.argv[1:]]
main()
