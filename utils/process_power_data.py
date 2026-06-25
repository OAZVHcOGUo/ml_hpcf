# import pandas as pd
# import numpy as np

# def main():
#     current_day = '16/12/2006' 
#     with open('./dataset/household_power_consumption_day.txt','a') as fout:
#         fout.write("Date;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3\n")
#         df = pd.read_csv('./dataset/household_power_consumption.txt',sep=';',na_values='?',
#                      low_memory=False)
#         gap, grp, v, gi, sm1, sm2, sm3=[], [], [], [], [], [], []

#         # print(df["Date"])

#         for row in df.itertuples(index=False):
#             if row[0] != current_day:

#                 fout.write(f"{current_day};{np.sum(gap)};{np.sum(grp)};{np.mean(v)};{np.mean(gi)};{np.sum(sm1)};{np.sum(sm2)};{np.sum(sm3)}\n")
#                 current_day = row[0]
#                 gap, grp, v, gi, sm1, sm2, sm3 = [], [], [], [], [], [], []

#             gap.append(row[2])
#             grp.append(row[3])
#             v.append(row[4])
#             gi.append(row[5])
#             sm1.append(row[6])
#             sm2.append(row[7])
#             sm3.append(row[8])
#         fout.write(f"{current_day};{np.sum(gap)};{np.sum(grp)};{np.mean(v)};{np.mean(gi)};{np.sum(sm1)};{np.sum(sm2)};{np.sum(sm3)}\n")
                
# if __name__ == "__main__":
#     main()


import pandas as pd
import numpy as np

def main():
    df = pd.read_csv('./dataset/household_power_consumption.txt', 
                     sep=';', 
                     na_values='?',
                     low_memory=False)
    
    # 按日期分组并聚合
    grouped = df.groupby('Date').agg({
        'Global_active_power': 'sum',
        'Global_reactive_power': 'sum',
        'Voltage': 'mean',
        'Global_intensity': 'mean',
        'Sub_metering_1': 'sum',
        'Sub_metering_2': 'sum',
        'Sub_metering_3': 'sum'
    }).reset_index()
    
    # 保存（保留列顺序）
    grouped.to_csv('./dataset/household_power_consumption_day.txt', 
                   sep=';', index=False)

if __name__ == "__main__":
    main()