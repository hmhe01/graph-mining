package com.graphlab;

import org.apache.hadoop.io.FloatWritable;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import java.io.File;
import java.io.FileReader;
import java.io.BufferedReader;
import java.net.URI;
import java.util.*;

import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.fs.Path;
import java.io.IOException;

public class PageRank {

    private static String input_path;
    private static String output_path;
    private static String T;
    private static String B;
    private static int node_count;
    private static HashSet<String> nodes = new HashSet<>();


    public static class Job1Mapper extends Mapper<LongWritable, Text, Text, IntWritable> {
        public void map(LongWritable key, Text value, Mapper.Context context)
                throws IOException, InterruptedException {
            String input = value.toString();
            String[] tokenizedString = input.split("\t");
            for (String n: tokenizedString){
                nodes.add(n);
                context.write(new Text(n), new IntWritable(1));
            }
        }
    }


    public static class Job1Reducer extends Reducer<Text, IntWritable, Text, FloatWritable> {

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {
            node_count++;
        }

        @Override
        protected void cleanup(Context context)
                throws IOException, InterruptedException {
            for (String n : nodes){
                context.write(new Text(n), new FloatWritable((float)1/node_count));
            }
        }
    }

    public static class Job2Mapper extends Mapper<LongWritable, Text, Text, Text>  {

        public void map(LongWritable key, Text text, Mapper.Context context)
                throws IOException, InterruptedException {
            String record = text.toString();
            String[] row_record = record.split("\t");
            context.write(new Text(row_record[0]), new Text(row_record[1]));
        }
    }

    public static class Job2Reducer extends Reducer<Text, Text, Text, Text> {

        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {
            int count = 0;
            ArrayList<String> adj = new ArrayList<>();
            for (Text n: values){
                Text temp = new Text();
                temp.set(n);
                adj.add(temp.toString());
            }
            String val = String.join(",", adj);
            context.write(new Text(key), new Text(val));
        }
    }

    public static class Job3Mapper extends Mapper<LongWritable, Text, Text, FloatWritable>  {

        HashMap pr = new HashMap<String, Float>();

        @Override
        protected void setup(Mapper<LongWritable, Text, Text, FloatWritable>.Context context)
                throws IOException, InterruptedException {

            URI[] files =  context.getCacheFiles();

            if (files != null && files.length > 0) {
                BufferedReader dest_reader = new BufferedReader(new FileReader(new File(files[0])));
                String line;

                while ((line = dest_reader.readLine()) != null) {
                    String[] l = line.split(",");
                    pr.put(l[0], l[1]);
                }
            }
            super.setup(context);
        }

        public void map(LongWritable key, Text text, Mapper.Context context)
                throws IOException, InterruptedException {
            String record = text.toString();
            String[] row_record = record.split(",");
            for (int i = 1; i < row_record.length; i++){
                int out_len = row_record.length - 1;
                String pr_node = pr.get(row_record[0]).toString();
                float u = Float.parseFloat(pr_node) / out_len;
                context.write(new Text(row_record[i]), new FloatWritable(u));
            }
        }
    }

    public static class Job3Reducer extends Reducer<Text, FloatWritable, Text, FloatWritable> {

        public void reduce(Text key, Iterable<FloatWritable> values, Context context)
                throws IOException, InterruptedException {
            float offset = (1 - Float.parseFloat(B)) / node_count;
            float total = 0;
            for (FloatWritable val : values){
                total += Float.parseFloat(B) * Float.parseFloat(val.toString());
            }
            float result = total + offset;
            context.write(new Text(key), new FloatWritable(result));
        }
    }

    public static void main(String[] args) throws
            IOException, ClassNotFoundException, InterruptedException {

        for(int i = 0; i < args.length; ++i) {
            if (args[i].equals("--input_path")) {
                input_path = args[++i];
            } else if (args[i].equals("--outputScheme")){
                output_path = args[++i];
            } else if (args[i].equals("-T")){
                T = args[++i];
            } else if (args[i].equals("-B")) {
                B = args[++i];
            }
        }

        Configuration conf = new Configuration();
        conf.set("mapred.textoutputformat.separator", ",");
        conf.set("mapreduce.job.queuename", "default");

        Job PagerankJob1 = Job.getInstance(conf, "PagerankJob1");

        // required for this to work on flux
        PagerankJob1.setJarByClass(PageRank.class);

        PagerankJob1.setMapperClass(Job1Mapper.class);
        PagerankJob1.setReducerClass(Job1Reducer.class);

        PagerankJob1.setMapOutputKeyClass(Text.class);
        PagerankJob1.setMapOutputValueClass(IntWritable.class);

        PagerankJob1.setOutputKeyClass(Text.class);
        PagerankJob1.setOutputValueClass(FloatWritable.class);

        PagerankJob1.setInputFormatClass(TextInputFormat.class);
        PagerankJob1.setOutputFormatClass(TextOutputFormat.class);

        FileInputFormat.addInputPath(PagerankJob1, new Path(input_path));
        FileOutputFormat.setOutputPath(PagerankJob1, new Path(output_path+"2")); // pr vector

        PagerankJob1.waitForCompletion(true);

        Job PagerankJob2 = Job.getInstance(conf, "PagerankJob2");

        PagerankJob2.setJarByClass(PageRank.class);

        PagerankJob2.setMapperClass(Job2Mapper.class);
        PagerankJob2.setReducerClass(Job2Reducer.class);

        PagerankJob2.setMapOutputKeyClass(Text.class);
        PagerankJob2.setMapOutputValueClass(Text.class);

        PagerankJob2.setOutputKeyClass(Text.class);
        PagerankJob2.setOutputValueClass(Text.class);

        PagerankJob2.setInputFormatClass(TextInputFormat.class);
        PagerankJob2.setOutputFormatClass(TextOutputFormat.class);

        FileInputFormat.addInputPath(PagerankJob2, new Path(input_path));
        FileOutputFormat.setOutputPath(PagerankJob2, new Path(output_path+"1")); // outlink list vector

        PagerankJob2.waitForCompletion(true);

        for (int i = 1; i < Integer.parseInt(T)+1; i++){

            int cur_i = i+1;
            Job PagerankJob3 = Job.getInstance(conf, "PagerankJob3");

            PagerankJob3.setJarByClass(PageRank.class);

            PagerankJob3.setMapperClass(Job3Mapper.class);
            PagerankJob3.setReducerClass(Job3Reducer.class);

            PagerankJob3.addCacheFile(new File(output_path+cur_i+"/part-r-00000").toURI());

            PagerankJob3.setMapOutputKeyClass(Text.class);
            PagerankJob3.setMapOutputValueClass(FloatWritable.class);

            PagerankJob3.setOutputKeyClass(Text.class);
            PagerankJob3.setOutputValueClass(FloatWritable.class);

            PagerankJob3.setInputFormatClass(TextInputFormat.class);
            PagerankJob3.setOutputFormatClass(TextOutputFormat.class);

            FileInputFormat.addInputPath(PagerankJob3, new Path(output_path+"1/part-r-00000"));
            int new_cur = cur_i + 1;
            FileOutputFormat.setOutputPath(PagerankJob3, new Path(output_path+new_cur));

            PagerankJob3.waitForCompletion(true);
        }

    }

}
