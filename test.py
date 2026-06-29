import numpy as np
import pandas as pd
from skfuzzy import control as ctrl
import time



class FuzzyTraffic:

    def __init__(self, file):
        self.fileName = file
        self.df = pd.read_csv(self.fileName)
        self.df = self.df[11:]
        self.df.reset_index(drop=True, inplace=True)

    def section(self, bottom, top):
        return self.df[bottom:min(top, len(self.df))]

    def average_time(self, sdf):
        total = 0
        total_count = 0
        for index, row in sdf.iterrows():
            total += row['TimeInFrame']
            total_count += 1
        return total / total_count


    def traffic_test(self):
        time_start = time.time()
        timeDriving = ctrl.Antecedent(np.arange(0, 50, 1), 'timeDriving')
        numCars = ctrl.Antecedent(np.arange(0, 50, 1), 'numCars')
        greenLight = ctrl.Consequent(np.arange(0, 100, 1), 'greenLight')

        timeDriving.automf(3)
        numCars.automf(3)
        greenLight.automf(3)

        # Logical names are flipped for time driving as long time is bad but is classified as good
        rule1 = ctrl.Rule(timeDriving['good'] | numCars['good'], greenLight['good'])
        rule2 = ctrl.Rule(timeDriving['average'] | numCars['average'], greenLight['average'])
        rule3 = ctrl.Rule(timeDriving['poor'] | numCars['poor'], greenLight['poor'])

        light_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
        top = 50
        while top < len(self.df):
            time1 = time.time()
            light = ctrl.ControlSystemSimulation(light_ctrl)
            section = self.section(top - 50, top)
            average = self.average_time(section)
            light.input['timeDriving'] = average
            light.input['numCars'] = len(section)
            light.compute()
            time2 = time.time()
            print("The recommended ratio of time for one direction green light is:")
            print(light.output['greenLight'])
            print("time to process:")
            print(time2 - time1)
            top += 50
            print()
        time_end = time.time()
        print("final time:" + str(time_end - time_start))





def main():
    YOLO_file = "YOLO_output.csv"
    deepstream_file = "DeepStream_output.csv"
    yTraffic = FuzzyTraffic(YOLO_file)
    dTraffic = FuzzyTraffic(deepstream_file)
    yTraffic.traffic_test()
    #dTraffic.traffic_test()

if __name__ == '__main__':
    main()